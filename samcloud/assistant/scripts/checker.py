# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Static check of an agent script (AST whitelist) before it is stored or run.

The check is the first of three layers (static check, restricted builtins + audit hook in the child process, separate
process with a time / memory / output limit; see :mod:`samcloud.assistant.scripts.sandbox`).  It rejects everything a
geometry script does not need, with messages the model can act on (line number + what to change):

* imports only from :data:`ALLOWED_MODULES` (``math``, ``statistics``, ``itertools``, ``functools``, ``collections``,
  ``numpy`` incl. ``numpy.linalg``, ``shapely`` incl. ``geometry`` / ``ops`` / ``affinity`` / ``validation`` /
  ``prepared``); no ``from x import *``;
* no names like ``open``, ``exec``, ``eval``, ``compile``, ``__import__``, ``globals``, ``locals``, ``vars``, ``input``,
  ``breakpoint``, ``type``, ``object``, ``super``; ``getattr`` / ``hasattr`` only with a literal, public name;
  ``setattr`` / ``delattr`` never;
* no attribute or name that starts with ``_`` (dunder access is the classic escape out of restricted builtins), no
  frame / code / traceback attributes (``gi_frame``, ``f_globals``, ``tb_frame`` ...), no file / pickle / ctypes
  helpers of numpy (``load``, ``save``, ``tofile``, ``fromfile``, ``memmap``, ``ctypes``, ``lib`` ...);
* no string constant containing ``__`` (format-string attribute tricks);
* no ``class``, ``global``, ``nonlocal``, ``with``, ``async`` / ``await``;
* a size limit; ``def run(data, params)`` must exist at module level.
"""

from __future__ import annotations

import ast
import hashlib
from dataclasses import dataclass, field

ALLOWED_MODULES: frozenset[str] = frozenset({
    "math", "statistics", "itertools", "functools", "collections",
    "numpy", "numpy.linalg",
    "shapely", "shapely.geometry", "shapely.ops", "shapely.affinity", "shapely.validation", "shapely.prepared",
})
FORBIDDEN_NAMES: frozenset[str] = frozenset({
    "open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "input", "breakpoint", "help",
    "memoryview", "type", "object", "super", "classmethod", "staticmethod", "property", "setattr", "delattr",
    "exit", "quit", "copyright", "credits", "license", "dir", "id", "callable", "issubclass",
    # modules that must never be reachable, also as a bare name
    "os", "sys", "subprocess", "socket", "ctypes", "pathlib", "io", "shutil", "importlib", "builtins", "pickle",
    "marshal", "gc", "inspect", "threading", "multiprocessing", "signal", "urllib", "http", "requests", "tempfile",
    "glob", "winreg", "msvcrt", "code", "codeop", "runpy", "pty", "asyncio", "weakref",
})
# attribute names never allowed (file / pickle / ctypes helpers of numpy and shapely, frame / code internals)
FORBIDDEN_ATTRIBUTES: frozenset[str] = frozenset({
    "load", "loads", "save", "savez", "savez_compressed", "savetxt", "loadtxt", "genfromtxt", "fromfile", "tofile",
    "dump", "dumps", "memmap", "ctypes", "ctypeslib", "lib", "core", "f2py", "distutils", "testing", "DataSource",
    "fromregex", "open", "system", "popen", "exec", "eval", "compile", "show_config", "get_include", "geos",
    "format_map", "mro", "func_globals", "func_code", "im_func", "im_self", "geterrcall", "seterrcall",
    "setbufsize", "add_docstring", "add_newdoc", "byte_bounds", "who", "info", "source",
})
FORBIDDEN_ATTRIBUTE_PREFIXES: tuple[str, ...] = ("_", "gi_", "cr_", "ag_", "f_", "tb_", "co_", "im_", "func_")
ATTR_BUILTINS_LITERAL: frozenset[str] = frozenset({"getattr", "hasattr"})
DEFAULT_MAX_CODE_CHARS = 20000
MAX_AST_NODES = 20000


@dataclass
class CheckResult:
    """Outcome of :func:`check_code`: ``ok`` and, when not ok, one line per problem (``line N: ...``)."""

    ok: bool
    problems: list[str] = field(default_factory=list)
    normalized: str = ""
    code_hash: str = ""

    def message(self) -> str:
        if self.ok:
            return ""
        head = "The script was rejected by the static check (fix every point and send it again):"
        return head + "\n" + "\n".join(f"- {line}" for line in self.problems[:20])


def normalize_code(code: str) -> str:
    """The code without comments and formatting differences (``ast.unparse``); the raw text when it does not parse."""
    try:
        return ast.unparse(ast.parse(code))
    except (SyntaxError, ValueError, RecursionError):
        return code.strip()


def code_hash(code: str) -> str:
    """sha256 of the normalised code: identical scripts (up to comments / formatting) have the same hash."""
    return hashlib.sha256(normalize_code(code).encode("utf-8")).hexdigest()


def _forbidden_attribute(name: str) -> str | None:
    if name in FORBIDDEN_ATTRIBUTES:
        return f"attribute '.{name}' is not allowed (file, pickle, ctypes or interpreter internals)"
    for prefix in FORBIDDEN_ATTRIBUTE_PREFIXES:
        if name.startswith(prefix):
            if prefix == "_":
                return f"attribute '.{name}' is not allowed (no private or dunder attributes)"
            return f"attribute '.{name}' is not allowed (frame / code internals)"
    return None


def _module_allowed(module: str) -> bool:
    return module in ALLOWED_MODULES


class _Checker(ast.NodeVisitor):
    def __init__(self) -> None:
        self.problems: list[str] = []
        self.nodes = 0

    def add(self, node: ast.AST, text: str) -> None:
        line = getattr(node, "lineno", 0)
        self.problems.append(f"line {line}: {text}")

    def generic_visit(self, node: ast.AST) -> None:
        self.nodes += 1
        super().generic_visit(node)

    # ------------------------------------------------------------------------------------------------- imports
    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if not _module_allowed(alias.name):
                self.add(node, f"import of '{alias.name}' is not allowed; allowed modules: "
                               f"{', '.join(sorted(ALLOWED_MODULES))}")
            if alias.asname and alias.asname.startswith("_"):
                self.add(node, f"alias '{alias.asname}' must not start with '_'")
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        module = node.module or ""
        if node.level:
            self.add(node, "relative imports are not allowed")
        elif not _module_allowed(module):
            self.add(node, f"import from '{module}' is not allowed; allowed modules: {', '.join(sorted(ALLOWED_MODULES))}")
        for alias in node.names:
            if alias.name == "*":
                self.add(node, f"'from {module} import *' is not allowed; import the names you need")
                continue
            full = f"{module}.{alias.name}"
            if full in ALLOWED_MODULES:
                continue
            problem = _forbidden_attribute(alias.name)
            if problem or alias.name in FORBIDDEN_NAMES:
                self.add(node, f"importing '{alias.name}' from '{module}' is not allowed")
            if alias.asname and alias.asname.startswith("_"):
                self.add(node, f"alias '{alias.asname}' must not start with '_'")
        self.generic_visit(node)

    # --------------------------------------------------------------------------------------------- names, attrs
    def visit_Name(self, node: ast.Name) -> None:
        if node.id in FORBIDDEN_NAMES:
            self.add(node, f"name '{node.id}' is not allowed")
        elif node.id.startswith("_"):
            self.add(node, f"name '{node.id}' must not start with '_'")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        problem = _forbidden_attribute(node.attr)
        if problem:
            self.add(node, problem)
        self.generic_visit(node)

    def visit_arg(self, node: ast.arg) -> None:
        if node.arg.startswith("_") or node.arg in FORBIDDEN_NAMES:
            self.add(node, f"argument name '{node.arg}' is not allowed")
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, str) and "__" in node.value:
            self.add(node, "string constants must not contain '__'")
        elif isinstance(node.value, bytes):
            self.add(node, "bytes constants are not allowed")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if isinstance(func, ast.Name) and func.id in ATTR_BUILTINS_LITERAL:
            name_arg = node.args[1] if len(node.args) > 1 else None
            if not (isinstance(name_arg, ast.Constant) and isinstance(name_arg.value, str)):
                self.add(node, f"{func.id}() needs a literal attribute name")
            else:
                problem = _forbidden_attribute(name_arg.value)
                if problem:
                    self.add(node, f"{func.id}(): {problem}")
        if isinstance(func, ast.Attribute) and func.attr == "format" and isinstance(func.value, ast.Constant):
            text = str(func.value.value)
            if "." in text.split("}")[0] or "[" in text:
                self.add(node, "str.format with attribute or index fields is not allowed; use an f-string")
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        if node.name.startswith("_"):
            self.add(node, f"function name '{node.name}' must not start with '_'")
        if node.decorator_list:
            self.add(node, "decorators are not allowed")
        self.generic_visit(node)

    def visit_keyword(self, node: ast.keyword) -> None:
        if node.arg and node.arg.startswith("_"):
            self.add(node, f"keyword '{node.arg}' must not start with '_'")
        self.generic_visit(node)

    # --------------------------------------------------------------------------------------- forbidden statements
    def _deny(self, node: ast.AST, what: str) -> None:
        self.add(node, f"{what} is not allowed")
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._deny(node, "'class'")

    def visit_Global(self, node: ast.Global) -> None:
        self._deny(node, "'global'")

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        self._deny(node, "'nonlocal'")

    def visit_With(self, node: ast.With) -> None:
        self._deny(node, "'with'")

    def visit_AsyncWith(self, node: ast.AsyncWith) -> None:
        self._deny(node, "'async with'")

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._deny(node, "'async def'")

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self._deny(node, "'async for'")

    def visit_Await(self, node: ast.Await) -> None:
        self._deny(node, "'await'")


def check_code(code: str, *, max_chars: int = DEFAULT_MAX_CODE_CHARS, run_args: int = 2) -> CheckResult:
    """Static AST whitelist check of ``code``; never raises.  ``run_args`` = the positional arguments ``run`` must take
    (2 = an agent script ``run(data, params)``, 1 = a slot version of the tournament ``run(evidence)``)."""
    signature = "run(data, params)" if run_args == 2 else "run(evidence)"
    if not isinstance(code, str) or not code.strip():
        return CheckResult(False, [f"line 0: the script is empty; send Python source that defines {signature}"])
    if len(code) > max_chars:
        return CheckResult(False, [f"line 0: the script has {len(code)} characters; the limit is {max_chars}"])
    if "\x00" in code:
        return CheckResult(False, ["line 0: the script contains a NUL character"])
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as error:
        return CheckResult(False, [f"line {error.lineno or 0}: syntax error: {error.msg}"])
    except (ValueError, RecursionError, MemoryError) as error:
        return CheckResult(False, [f"line 0: the script cannot be parsed: {type(error).__name__}"])
    checker = _Checker()
    try:
        checker.visit(tree)
    except RecursionError:
        return CheckResult(False, ["line 0: the script is nested too deeply"])
    problems = list(checker.problems)
    if checker.nodes > MAX_AST_NODES:
        problems.append(f"line 0: the script is too large ({checker.nodes} syntax nodes, limit {MAX_AST_NODES})")
    run_defs = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "run"]
    if not run_defs:
        problems.append(f"line 0: define a module-level function 'def {signature}:'"
                        + (" that returns {'result': ..., 'edits': [...]}" if run_args == 2 else ""))
    else:
        positional = run_defs[0].args.posonlyargs + run_defs[0].args.args
        if len(positional) != run_args:
            problems.append(f"line {run_defs[0].lineno}: run must take exactly {'two arguments' if run_args == 2 else 'one argument'}: {signature}")
    for node in tree.body:  # module level: only imports, definitions and plain constants
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef)):
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue  # docstring
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and _is_literal(node.value):
            continue
        problems.append(f"line {getattr(node, 'lineno', 0)}: only imports, functions and constant assignments are "
                        "allowed at module level; put the work into run()")
    if problems:
        return CheckResult(False, problems)
    normalized = ast.unparse(tree)
    return CheckResult(True, [], normalized, hashlib.sha256(normalized.encode("utf-8")).hexdigest())


def _is_literal(node: ast.AST | None) -> bool:
    if node is None:
        return True
    try:
        ast.literal_eval(node)
        return True
    except (ValueError, TypeError, SyntaxError, RecursionError, MemoryError):
        return False
