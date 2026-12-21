# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Child process of the script sandbox: ``python -I _runner.py`` (stdin JSON in, stdout JSON out).

Standalone on purpose: it imports nothing from SAMcloud.  Input ``{"code", "data", "params", "max_output"}``; output
``{"ok": true, "result": ..., "edits": [...], "log": [...]}`` or ``{"ok": false, "error": "...", "error_kind": ...}``.

Layers inside this process (the static AST check ran before in the parent, the time / memory / process limits come
from the parent):

* the allowed modules are imported BEFORE the user code runs, then an audit hook (``sys.addaudithook``, cannot be
  removed) refuses file access outside the Python installation, sockets, subprocesses, ctypes, frame inspection,
  new imports of other modules, a second ``exec`` / ``compile`` and similar events;
* the user code runs with restricted builtins (no ``open``, ``__import__`` only for the allowed modules, no
  ``getattr`` of private names, ``print`` collected into a short log);
* the result is converted to plain JSON here (numpy values, shapely geometries) and its size is capped.
"""

import json
import math
import sys

ALLOWED_MODULES = (
    "math", "statistics", "itertools", "functools", "collections",
    "numpy", "numpy.linalg",
    "shapely", "shapely.geometry", "shapely.ops", "shapely.affinity", "shapely.validation", "shapely.prepared",
)
ALLOWED_TOP = {name.split(".")[0] for name in ALLOWED_MODULES}
BLOCKED_EVENT_PREFIXES = (
    "socket.", "subprocess.", "os.system", "os.exec", "os.spawn", "os.posix_spawn", "os.startfile", "os.fork",
    "os.kill", "os.putenv", "os.unsetenv", "os.remove", "os.unlink", "os.rename", "os.rmdir", "os.mkdir",
    "os.chmod", "os.chdir", "os.symlink", "os.link", "os.truncate", "os.listdir", "os.scandir", "os.walk",
    "shutil.", "ctypes.", "winreg.", "msvcrt.", "urllib.", "http.", "ftplib.", "smtplib.", "poplib.", "imaplib.",
    "nntplib.", "telnetlib.", "webbrowser.", "sys._getframe", "sys._current_frames", "sys.settrace", "sys.setprofile",
    "sys.addaudithook", "sys.set_asyncgen_hooks", "gc.get_", "function.__new__", "code.__new__", "marshal.",
    "pickle.", "_winapi.", "mmap.", "sqlite3.", "cpython.run_", "cpython._PySys_ClearAuditHooks", "object.__setattr__",
    "object.__delattr__", "builtins.input", "import",
)
RUNTIME_DENIED_ATTRIBUTES = frozenset({
    "load", "loads", "save", "savez", "savez_compressed", "savetxt", "loadtxt", "genfromtxt", "fromfile", "tofile",
    "dump", "dumps", "memmap", "ctypes", "ctypeslib", "lib", "core", "f2py", "distutils", "testing", "DataSource",
    "fromregex", "open", "system", "popen", "geos", "mro",
})
MAX_LOG_LINES = 50
MAX_LOG_CHARS = 4000


def _python_roots():
    import os

    roots = set()
    for value in (sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix):
        if value:
            roots.add(os.path.normcase(os.path.realpath(value)))
    return tuple(sorted(roots))


def _install_audit_hook(state):
    import os

    roots = _python_roots()

    def inside_python(path):
        try:
            if isinstance(path, int):
                return False
            text = os.fsdecode(path)
            real = os.path.normcase(os.path.realpath(text))
        except Exception:  # noqa: BLE001 - anything odd is refused
            return False
        return any(real == root or real.startswith(root + os.sep) for root in roots)

    def hook(event, args):
        if not state["armed"]:
            return
        if event == "exec":
            if state["exec_left"] > 0:
                state["exec_left"] -= 1
                return
            raise PermissionError("sandbox: exec is not allowed")
        if event == "compile":
            if state["exec_left"] > 0:
                return
            raise PermissionError("sandbox: compile is not allowed")
        if event == "open":
            path = args[0] if args else None
            mode = args[1] if len(args) > 1 else "r"
            flags = args[2] if len(args) > 2 else 0
            writing = isinstance(mode, str) and any(ch in mode for ch in "wax+")
            if isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC):
                writing = True
            if writing or not inside_python(path):
                raise PermissionError("sandbox: file access is not allowed")
            return
        if event == "import":
            module = str(args[0]) if args else ""
            if module.split(".")[0] in ALLOWED_TOP:
                return  # lazily loaded parts of numpy / shapely (read from the installation only, see "open")
            raise PermissionError(f"sandbox: import of {module!r} is not allowed")
        for prefix in BLOCKED_EVENT_PREFIXES:
            if event.startswith(prefix):
                raise PermissionError(f"sandbox: {event} is not allowed")

    sys.addaudithook(hook)


def _to_json(value, depth=0):
    """Plain JSON value of ``value`` (numpy scalars / arrays, shapely geometries, tuples, sets); NaN / inf -> None."""
    if depth > 60:
        raise ValueError("result nested too deeply")
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): _to_json(item, depth + 1) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_to_json(item, depth + 1) for item in value]
    numpy = sys.modules.get("numpy")
    if numpy is not None:
        if isinstance(value, numpy.ndarray):
            return _to_json(value.tolist(), depth + 1)
        if isinstance(value, numpy.generic):
            return _to_json(value.item(), depth + 1)
    geo = getattr(value, "__geo_interface__", None)
    if isinstance(geo, dict):
        return _to_json(geo, depth + 1)
    raise TypeError(f"result value of type {type(value).__name__} is not JSON")


def _safe_builtins(log, allowed_modules):
    import builtins as real

    real_import = real.__import__

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):  # noqa: A002 - builtin signature
        # the script's own imports were checked statically (only ALLOWED_MODULES); numpy / shapely C code also
        # imports its private submodules through the calling frame's builtins, so their packages are allowed here
        if level or str(name).split(".")[0] not in ALLOWED_TOP:
            raise ImportError(f"import of {name!r} is not allowed in a SAMcloud script")
        return real_import(name, globals, locals, fromlist, level)

    def safe_getattr(obj, name, *default):
        if not isinstance(name, str) or name.startswith("_") or name in RUNTIME_DENIED_ATTRIBUTES:
            raise AttributeError(f"attribute {name!r} is not allowed in a SAMcloud script")
        return real.getattr(obj, name, *default)

    def safe_hasattr(obj, name):
        if not isinstance(name, str) or name.startswith("_") or name in RUNTIME_DENIED_ATTRIBUTES:
            return False
        return real.hasattr(obj, name)

    def safe_print(*args, sep=" ", end="\n", **_kwargs):
        if len(log) >= MAX_LOG_LINES:
            return
        text = sep.join(str(arg) for arg in args) + ("" if end == "\n" else str(end))
        log.append(text[:400])

    names = (
        "abs", "all", "any", "bool", "dict", "divmod", "enumerate", "filter", "float", "frozenset", "int", "isinstance",
        "iter", "len", "list", "map", "max", "min", "next", "pow", "range", "repr", "reversed", "round", "set",
        "slice", "sorted", "str", "sum", "tuple", "zip", "chr", "ord", "hash", "format", "bin", "hex", "oct",
        "complex", "ascii",
        "Exception", "ArithmeticError", "AssertionError", "AttributeError", "IndexError", "KeyError", "LookupError",
        "OverflowError", "RuntimeError", "StopIteration", "TypeError", "ValueError", "ZeroDivisionError",
        "NotImplementedError", "FloatingPointError",
        "True", "False", "None", "NotImplemented", "Ellipsis",
    )
    safe = {name: real.__dict__[name] for name in names if name in real.__dict__}
    safe.update({"__import__": guarded_import, "getattr": safe_getattr, "hasattr": safe_hasattr, "print": safe_print,
                 "__build_class__": None})
    return safe


def _emit(payload, max_output):
    text = json.dumps(payload, ensure_ascii=True, allow_nan=False)
    if len(text) > max_output:
        text = json.dumps({"ok": False, "error_kind": "output_too_large",
                           "error": f"the script returned {len(text)} characters of JSON; the limit is {max_output}. "
                                    "Return a compact summary (rounded numbers, only the elements that matter)."})
    out = sys.__stdout__.buffer
    out.write(text.encode("ascii"))
    out.flush()


def main():
    raw = sys.stdin.buffer.read()
    try:
        request = json.loads(raw.decode("utf-8"))
    except Exception as error:  # noqa: BLE001
        _emit({"ok": False, "error_kind": "bad_request", "error": f"bad request: {type(error).__name__}"}, 100000)
        return
    max_output = int(request.get("max_output") or 512 * 1024)
    code = str(request.get("code") or "")
    data = request.get("data")
    params = request.get("params") or {}
    if not isinstance(data, dict):
        data = {"value": data}
    if not isinstance(params, dict):
        params = {}
    # import everything a script may use while files can still be read, then arm the audit hook
    import collections  # noqa: F401
    import functools  # noqa: F401
    import importlib
    import itertools  # noqa: F401
    import statistics  # noqa: F401

    for module in ALLOWED_MODULES:
        try:
            importlib.import_module(module)
        except Exception:  # noqa: BLE001 - a missing optional module only fails the script that imports it
            pass
    import io
    import traceback

    log = []
    sys.stdout = io.StringIO()  # anything written to sys.stdout by libraries never reaches the JSON channel
    allowed = {name for name in ALLOWED_MODULES if name in sys.modules}
    namespace = {"__builtins__": _safe_builtins(log, allowed), "__name__": "samcloud_script"}
    state = {"armed": False, "exec_left": 1}
    try:
        compiled = compile(code, "<script>", "exec")
    except SyntaxError as error:
        _emit({"ok": False, "error_kind": "syntax", "error": f"line {error.lineno}: {error.msg}"}, max_output)
        return
    _install_audit_hook(state)
    state["armed"] = True
    try:
        exec(compiled, namespace)  # noqa: S102 - statically checked, restricted builtins, audit hook armed
        run = namespace.get("run")
        if not callable(run):
            raise TypeError("the script defines no function run(data, params)")
        output = run(data, params)
        if output is None:
            output = {}
        if not isinstance(output, dict):
            output = {"result": output}
        result = _to_json(output.get("result"))
        edits = output.get("edits") or []
        if not isinstance(edits, (list, tuple)):
            raise TypeError("'edits' must be a list of op dicts")
        edits = _to_json(list(edits))
        payload = {"ok": True, "result": result, "edits": edits, "log": _to_json(log)[:MAX_LOG_LINES]}
    except MemoryError:
        payload = {"ok": False, "error_kind": "memory", "error": "the script ran out of memory"}
    except RecursionError:
        payload = {"ok": False, "error_kind": "error", "error": "RecursionError: maximum recursion depth exceeded"}
    except BaseException as error:  # noqa: BLE001 - every script failure becomes an error result
        frames = [frame for frame in traceback.extract_tb(error.__traceback__) if frame.filename == "<script>"]
        where = f"line {frames[-1].lineno}: " if frames else ""
        kind = "blocked" if isinstance(error, ImportError) or "sandbox" in str(error) else "error"
        payload = {"ok": False, "error_kind": kind, "error": f"{where}{type(error).__name__}: {str(error)[:500]}"}
    log_text = "\n".join(log)
    if len(log_text) > MAX_LOG_CHARS and payload.get("ok"):
        payload["log"] = [log_text[:MAX_LOG_CHARS]]
    try:
        _emit(payload, max_output)
    except (TypeError, ValueError) as error:
        _emit({"ok": False, "error_kind": "error", "error": f"result is not JSON: {error}"}, max_output)


if __name__ == "__main__":
    main()
