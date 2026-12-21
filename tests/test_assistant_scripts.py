# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Sandboxed agent scripts: static check, sandbox limits, candidates, auto-adoption, retiring, export, tools."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from samcloud.assistant import scripts as agent_scripts
from samcloud.assistant.scripts import api, checker, config, sandbox, store
from samcloud.assistant.scripts.sandbox import SandboxLimits, run_sandboxed


@pytest.fixture(autouse=True)
def _isolated_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Every test gets its own knowledge dir, an empty library and the repository defaults (no user settings)."""
    monkeypatch.setenv("SAMCLOUD_AI_KNOWLEDGE_DIR", str(tmp_path / "knowledge"))
    monkeypatch.delenv("SAMCLOUD_AI_SCRIPTS", raising=False)
    monkeypatch.setattr(store, "LIBRARY_DIR", tmp_path / "library")
    from samcloud.assistant import settings as assistant_settings

    monkeypatch.setattr(config, "_paths", lambda: (assistant_settings.DEFAULTS_PATH, tmp_path / "user.yaml"))
    return tmp_path


GOOD_SCRIPT = '''
import math
import numpy as np
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

def run(data, params):
    minimum = float(params.get("min_thickness", 0.1))
    walls = [e for e in data.get("elements", []) if e.get("type") == "wall"]
    edits = []
    for wall in walls:
        if wall["thickness"] < minimum:
            edits.append({"op": "set_wall_thickness", "target": wall["id"],
                          "params": {"thickness_m": minimum}, "reason": "thinner than the minimum"})
    lengths = np.array([LineString(w["axis"]).length for w in walls])
    area = unary_union([Polygon(r["outline"]) for r in data.get("rooms", [])]).area
    return {"result": {"walls": len(walls), "mean_length": float(lengths.mean()) if len(lengths) else 0.0,
                       "room_area": round(area, 3), "pi": math.pi}, "edits": edits}
'''

SNAPSHOT = {
    "elements": [
        {"id": "W001", "type": "wall", "thickness": 0.06, "axis": [[0, 0], [4, 0]]},
        {"id": "W002", "type": "wall", "thickness": 0.2, "axis": [[4, 0], [4, 3]]},
    ],
    "rooms": [{"id": "R001", "outline": [[0, 0], [4, 0], [4, 3], [0, 3]]}],
}


def _ctx(project: str = "p1", kind: str = "indoor") -> api.ScriptContext:
    return api.ScriptContext(kind=kind, scope="level_1", project_hash=project, data=json.loads(json.dumps(SNAPSHOT)))


# ------------------------------------------------------------------------------------------------- static check
FORBIDDEN = {
    "import_os": "import os\ndef run(data, params):\n    return {}",
    "import_sys": "import sys\ndef run(data, params):\n    return {}",
    "import_subprocess": "import subprocess\ndef run(data, params):\n    return {}",
    "import_socket": "import socket\ndef run(data, params):\n    return {}",
    "import_ctypes": "import ctypes\ndef run(data, params):\n    return {}",
    "import_pathlib": "import pathlib\ndef run(data, params):\n    return {}",
    "import_io": "import io\ndef run(data, params):\n    return {}",
    "from_os": "from os import path\ndef run(data, params):\n    return {}",
    "import_inside_run": "def run(data, params):\n    import shutil\n    return {}",
    "numpy_lib": "import numpy.lib\ndef run(data, params):\n    return {}",
    "star_import": "from numpy import *\ndef run(data, params):\n    return {}",
    "relative_import": "from . import x\ndef run(data, params):\n    return {}",
    "open": "def run(data, params):\n    return {'result': open('x').read()}",
    "exec": "def run(data, params):\n    exec('1')\n    return {}",
    "eval": "def run(data, params):\n    return {'result': eval('1')}",
    "compile": "def run(data, params):\n    compile('1', 'x', 'eval')\n    return {}",
    "dunder_import": "def run(data, params):\n    __import__('os')\n    return {}",
    "globals": "def run(data, params):\n    return {'result': list(globals())}",
    "locals": "def run(data, params):\n    return {'result': list(locals())}",
    "vars": "def run(data, params):\n    return {'result': vars(data)}",
    "getattr_non_literal": "def run(data, params):\n    name = 'keys'\n    return {'result': getattr(data, name)()}",
    "getattr_dunder_literal": "def run(data, params):\n    return {'result': getattr(data, 'x' + 'y')}",
    "setattr": "def run(data, params):\n    setattr(data, 'a', 1)\n    return {}",
    "delattr": "def run(data, params):\n    delattr(data, 'a')\n    return {}",
    "dunder_attribute": "def run(data, params):\n    return {'result': str(data.__class__)}",
    "subclasses_escape": "def run(data, params):\n    return {'result': ().__class__.__bases__[0].__subclasses__()}",
    "private_attribute": "import numpy as np\ndef run(data, params):\n    return {'result': np._core}",
    "numpy_load": "import numpy as np\ndef run(data, params):\n    return {'result': np.load('x.npy')}",
    "numpy_tofile": "import numpy as np\ndef run(data, params):\n    np.zeros(3).tofile('x')\n    return {}",
    "numpy_ctypes": "import numpy as np\ndef run(data, params):\n    return {'result': np.zeros(3).ctypes}",
    "from_numpy_load": "from numpy import load\ndef run(data, params):\n    return {}",
    "generator_frame": "def run(data, params):\n    g = (i for i in [1])\n    return {'result': g.gi_frame}",
    "class": "class A:\n    pass\ndef run(data, params):\n    return {}",
    "global": "X = 1\ndef run(data, params):\n    global X\n    return {}",
    "with": "def run(data, params):\n    with data:\n        pass\n    return {}",
    "async": "async def run(data, params):\n    return {}",
    "dunder_string": "def run(data, params):\n    return {'result': '__class__'}",
    "format_attribute": "def run(data, params):\n    return {'result': '{0.real}'.format(1)}",
    "type_builtin": "def run(data, params):\n    return {'result': type(data)}",
    "decorator": "import functools\n@functools.lru_cache\ndef run(data, params):\n    return {}",
    "module_level_call": "import math\nprint(math.pi)\ndef run(data, params):\n    return {}",
    "no_run": "def analyse(data, params):\n    return {}",
    "bytes_constant": "def run(data, params):\n    return {'result': len(b'abc')}",
}


@pytest.mark.parametrize("case", sorted(FORBIDDEN))
def test_static_check_blocks_each_forbidden_construct(case: str) -> None:
    result = checker.check_code(FORBIDDEN[case])
    assert not result.ok, case
    assert result.problems and all(line.startswith("line ") for line in result.problems)
    assert "rejected" in result.message()


def test_static_check_size_limit() -> None:
    code = "def run(data, params):\n    return {}\n" + "X = 1\n" * 5000
    assert not checker.check_code(code, max_chars=1000).ok
    assert "limit" in checker.check_code(code, max_chars=1000).problems[0]


def test_static_check_allows_numpy_and_shapely_math() -> None:
    result = checker.check_code(GOOD_SCRIPT)
    assert result.ok, result.problems
    assert result.code_hash and "def run" in result.normalized
    extra = ("import statistics\nimport itertools\nimport functools\nimport collections\nimport numpy.linalg\n"
             "from shapely import affinity\nfrom shapely.geometry import Point\nLIMIT = 0.5\n"
             "def run(data, params):\n    pts = [Point(0, 0), Point(1, 1)]\n"
             "    return {'result': [statistics.mean([1, 2]), getattr(pts[0], 'x'), hasattr(pts[0], 'y')]}\n")
    assert checker.check_code(extra).ok, checker.check_code(extra).problems


def test_identical_code_has_the_same_hash_regardless_of_comments() -> None:
    other = "# a comment\n" + GOOD_SCRIPT.replace("    minimum =", "    # note\n    minimum =")
    assert checker.code_hash(other) == checker.code_hash(GOOD_SCRIPT)


# ------------------------------------------------------------------------------------------------------ sandbox
def test_good_script_runs_and_returns_results_and_edits() -> None:
    outcome = run_sandboxed(checker.check_code(GOOD_SCRIPT).normalized, SNAPSHOT, {"min_thickness": 0.1})
    assert outcome.ok, outcome.error
    assert outcome.result["walls"] == 2 and outcome.result["room_area"] == 12.0
    assert outcome.edits == [{"op": "set_wall_thickness", "target": "W001", "params": {"thickness_m": 0.1},
                              "reason": "thinner than the minimum"}]
    if os.name == "nt":
        assert outcome.job_object


def test_timeout_kills_an_endless_loop() -> None:
    code = "def run(data, params):\n    while True:\n        pass\n"
    outcome = run_sandboxed(code, {}, limits=SandboxLimits(timeout_s=2.0))
    assert not outcome.ok and outcome.error_kind == "timeout"
    assert outcome.seconds < 9


def test_huge_output_is_capped() -> None:
    code = "def run(data, params):\n    return {'result': 'x' * 3000000}\n"
    outcome = run_sandboxed(code, {}, limits=SandboxLimits(max_output_bytes=100_000))
    assert not outcome.ok and outcome.error_kind == "output_too_large"


def test_raw_output_flood_is_cut_by_the_parent(tmp_path: Path) -> None:
    flood = "import sys\nsys.stdout.write('y' * 5000000)\nsys.stdout.flush()\n"
    interpreter = sandbox.interpreter()[0]
    spawned = sandbox._spawn([interpreter, "-I", "-c", flood], b"", SandboxLimits(max_output_bytes=50_000), tmp_path)
    assert spawned.output_capped and len(spawned.stdout) <= 50_000


def test_memory_limit_stops_a_memory_bomb() -> None:
    # 1.6 GB: fine for the machine, above the 512 MB limit of the script process (Job Object / RLIMIT_AS)
    code = ("import numpy as np\ndef run(data, params):\n    block = np.ones(200000000)\n"
            "    return {'result': float(block.sum())}\n")
    outcome = run_sandboxed(code, {}, limits=SandboxLimits(memory_mb=512, timeout_s=30))
    assert not outcome.ok and outcome.error_kind in ("memory", "crash"), outcome
    unlimited = run_sandboxed(code.replace("200000000", "1000"), {}, limits=SandboxLimits(memory_mb=512))
    assert unlimited.ok and unlimited.result == 1000.0


def test_child_env_has_no_tokens_or_proxies(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    secrets = {"ANTHROPIC_API_KEY": "sk-ant-x", "OPENAI_API_KEY": "sk-x", "OPENROUTER_API_KEY": "or-x",
               "CLAUDE_CODE_OAUTH_TOKEN": "tok", "GITHUB_TOKEN": "gh", "HTTPS_PROXY": "http://proxy:1",
               "HTTP_PROXY": "http://proxy:1", "PYTHONPATH": str(tmp_path), "AWS_SECRET_ACCESS_KEY": "aws"}
    for key, value in secrets.items():
        monkeypatch.setenv(key, value)
    env = sandbox.child_env(tmp_path)
    assert not set(secrets) & set(env)
    assert not any("TOKEN" in key or "KEY" in key or "PROXY" in key for key in env)
    probe = "import os, json, sys\nsys.stdout.write(json.dumps(dict(os.environ)))\n"
    spawned = sandbox._spawn([sandbox.interpreter()[0], "-I", "-c", probe], b"", SandboxLimits(), tmp_path)
    child = json.loads(spawned.stdout.decode("utf-8"))
    assert not set(secrets) & {key.upper() for key in child}
    assert all(value not in json.dumps(child) for value in ("sk-ant-x", "sk-x", "or-x", "http://proxy:1"))


def test_runtime_layers_block_files_and_imports_even_without_the_static_check(tmp_path: Path) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("1 2 3", encoding="utf-8")
    path = str(secret).replace("\\", "/")
    cases = {
        "open": f"def run(d, p):\n    return {{'result': open('{path}').read()}}",
        "import": "def run(d, p):\n    import os\n    return {'result': os.getcwd()}",
        "numpy_file": f"import numpy as np\ndef run(d, p):\n    return {{'result': np.loadtxt('{path}').tolist()}}",
        "getattr": "import numpy as np\ndef run(d, p):\n    return {'result': str(getattr(np, 'lo' + 'ad'))}",
    }
    for name, code in cases.items():
        outcome = run_sandboxed(code, {})
        assert not outcome.ok, name
        assert "1 2 3" not in json.dumps(outcome.result), name


@pytest.mark.skipif(os.name != "nt", reason="Windows Job Object")
def test_job_object_prevents_starting_another_process(tmp_path: Path) -> None:
    probe = ("import subprocess, sys\ntry:\n    subprocess.run([sys.executable, '-c', 'pass'], timeout=10)\n"
             "    sys.stdout.write('spawned')\nexcept Exception as error:\n    sys.stdout.write('blocked')\n")
    spawned = sandbox._spawn([sandbox.interpreter()[0], "-I", "-c", probe], b"", SandboxLimits(), tmp_path)
    assert spawned.job_object
    assert spawned.stdout == b"blocked"


# ------------------------------------------------------------------------------------------------ tool handling
def test_handle_run_script_returns_validated_edits_without_applying_them() -> None:
    ctx = _ctx()
    reply = agent_scripts.handle_script_call("run_script", {
        "name": "Thin Wall Fixer", "purpose": "Set walls thinner than a minimum to that minimum.",
        "code": GOOD_SCRIPT, "params": {"min_thickness": 0.1},
        "params_schema": {"type": "object", "properties": {"min_thickness": {"type": "number"}}}}, ctx)
    assert reply["ok"], reply["error"]
    assert reply["edits"] == [{"op": "set_wall_thickness", "target": "W001", "params": {"thickness_m": 0.1},
                               "reason": "thinner than the minimum"}]
    assert reply["result"]["walls"] == 2
    assert reply["status"] == "candidate" and reply["script_id"].startswith("indoor_thin_wall_fixer_")
    usage = ctx.usage[reply["script_id"]]
    assert usage["calls"] == 1 and usage["ok_calls"] == 1 and usage["proposed"] == 1
    meta = store.load_meta(reply["script_id"])
    assert meta["status"] == "candidate" and meta["kind"] == "indoor"
    assert meta["params_schema"]["properties"]["min_thickness"]["type"] == "number"
    assert (store.candidates_dir() / reply["script_id"] / "script.py").is_file()
    assert ctx.data == SNAPSHOT  # the snapshot is never changed


def test_bad_edits_are_dropped_with_a_reason_and_flat_ops_are_accepted() -> None:
    code = ("def run(data, params):\n    return {'edits': [\n"
            "        {'op': 'set_wall_thickness', 'target': 'W001', 'thickness_m': 0.12},\n"
            "        {'op': 'make_it_nice', 'target': 'W002'},\n"
            "        {'op': 'set_wall_thickness', 'target': 'W002', 'params': {'thickness_m': 0.1, 'colour': 1}},\n"
            "        {'op': 'set_wall_thickness', 'target': 'W002', 'params': {}},\n"
            "        'nonsense']}\n")
    reply = api.handle_script_call("mcp__samcloud__run_script", {"name": "x", "purpose": "test edits", "code": code},
                                   _ctx())
    assert reply["ok"]
    assert reply["edits"] == [{"op": "set_wall_thickness", "target": "W001", "params": {"thickness_m": 0.12},
                               "reason": "script x: test edits"}]
    text = " ".join(reply["warnings"])
    assert "unknown op 'make_it_nice'" in text and "colour" in text and "missing parameter" in text


def test_static_rejection_is_returned_to_the_agent_and_not_stored() -> None:
    reply = api.handle_script_call("run_script", {"name": "evil", "purpose": "read files",
                                                  "code": "import os\ndef run(data, params):\n    return {}"}, _ctx())
    assert not reply["ok"] and reply["error_kind"] == "static"
    assert "import of 'os' is not allowed" in reply["error"]
    assert store.all_metas() == []


def test_identical_code_is_the_same_candidate_and_a_similar_name_is_a_new_version() -> None:
    ctx = _ctx()
    first = api.handle_script_call("run_script", {"name": "thin_wall_fixer", "purpose": "Fix thin walls.",
                                                  "code": GOOD_SCRIPT}, ctx)
    again = api.handle_script_call("run_script", {"name": "other", "purpose": "Other.",
                                                  "code": "# comment\n" + GOOD_SCRIPT}, ctx)
    assert first["script_id"] == again["script_id"]
    changed = GOOD_SCRIPT.replace('0.1))', '0.12))')
    second = api.handle_script_call("run_script", {"name": "thin_wall_fixer2", "purpose": "Fix thin walls.",
                                                   "code": changed}, ctx)
    assert second["script_id"] != first["script_id"]
    new, old = store.load_meta(second["script_id"]), store.load_meta(first["script_id"])
    assert new["version"] == 2 and new["previous"] == first["script_id"]
    assert old["next"] == [second["script_id"]]
    assert ctx.usage[first["script_id"]]["calls"] == 2


def test_scripts_can_be_switched_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SAMCLOUD_AI_SCRIPTS", "0")
    assert api.script_tool_specs("indoor") == []
    reply = api.handle_script_call("run_script", {"name": "x", "purpose": "y", "code": GOOD_SCRIPT}, _ctx())
    assert not reply["ok"] and "switched off" in reply["error"]


def test_config_keys_are_read_from_the_yaml(tmp_path: Path) -> None:
    defaults = config.load_script_settings()
    assert defaults.scripts_enabled and defaults.scripts_auto_adopt and defaults.scripts_min_projects == 3
    assert defaults.scripts_max_reject_ratio == 0.5 and defaults.scripts_timeout_s == 20
    (tmp_path / "user.yaml").write_text("scripts_min_projects: 5\nscripts_timeout_s: 7\n", encoding="utf-8")
    overlaid = config.load_script_settings()
    assert overlaid.scripts_min_projects == 5 and overlaid.scripts_timeout_s == 7.0


def test_run_script_spec_describes_the_contract() -> None:
    specs = api.script_tool_specs("indoor")
    assert [spec["name"] for spec in specs] == ["run_script"]
    spec = specs[0]
    assert set(spec["parameters"]["required"]) == {"name", "purpose", "code"}
    assert "def run(data, params)" in spec["description"] and "set_wall_thickness" in spec["description"]
    outdoor = api.script_tool_specs("outdoor")[0]
    assert "set_building" in outdoor["description"] and "set_wall_thickness" not in outdoor["description"]
    assert len(api.script_tool_specs("indoor", compact=True)[0]["description"]) < len(spec["description"])


# ------------------------------------------------------------------------------------------------- adoption rule
def _register(code: str = GOOD_SCRIPT, name: str = "thin_wall_fixer") -> str:
    meta, _ = store.register_candidate("indoor", name, "Fix thin walls.", code)
    return meta["id"]


def _usage(accepted: int = 1, rejected: int = 0, errors: int = 0, timeouts: int = 0, calls: int = 1) -> dict:
    return {"calls": calls, "ok_calls": calls - errors - timeouts, "errors": errors, "timeouts": timeouts,
            "proposed": accepted + rejected, "results": calls - errors - timeouts, "accepted": accepted,
            "rejected": rejected}


def test_adoption_needs_exactly_three_distinct_projects() -> None:
    script_id = _register()
    assert api.record_run_outcome("hash_a", "indoor", {script_id: _usage()}, 70.0, 74.0) == []
    assert api.record_run_outcome("hash_a", "indoor", {script_id: _usage()}, 74.0, 75.0) == []  # same project
    assert api.record_run_outcome("hash_b", "indoor", {script_id: _usage()}, 60.0, 61.0) == []
    meta = store.load_meta(script_id)
    assert meta["status"] == "candidate" and any("2 of 3 projects" in item for item in meta["adoption_pending"])
    assert api.record_run_outcome("hash_c", "indoor", {script_id: _usage()}, 80.0, 80.5) == [script_id]
    assert store.load_meta(script_id)["status"] == "adopted"


def test_a_regression_blocks_adoption() -> None:
    script_id = _register()
    api.record_run_outcome("hash_a", "indoor", {script_id: _usage()}, 70.0, 75.0)
    api.record_run_outcome("hash_b", "indoor", {script_id: _usage()}, 70.0, 69.0)  # lower afterwards
    assert api.record_run_outcome("hash_c", "indoor", {script_id: _usage()}, 70.0, 79.0) == []
    meta = store.load_meta(script_id)
    assert meta["status"] == "candidate"
    assert any("lower score" in reason for reason in meta["adoption_pending"])


def test_qa_rejections_and_unused_runs_block_adoption() -> None:
    rejected = _register()
    for project in ("a", "b", "c"):
        api.record_run_outcome(project, "indoor", {rejected: _usage(accepted=1, rejected=1)}, 50.0, 51.0)
    assert store.load_meta(rejected)["status"] == "candidate"
    unused = _register(GOOD_SCRIPT.replace("0.1))", "0.15))"), "other_fixer")
    for project in ("a", "b", "c"):
        usage = _usage(accepted=0)
        usage.update({"results": 0, "used": False})
        api.record_run_outcome(project, "indoor", {unused: usage}, 50.0, 51.0)
    meta = store.load_meta(unused)
    assert meta["status"] == "candidate" and any("without an accepted edit" in r for r in meta["adoption_pending"])


def test_a_recent_crash_blocks_adoption_and_three_consecutive_failures_retire() -> None:
    script_id = _register()
    api.record_run_outcome("a", "indoor", {script_id: _usage()}, 50.0, 52.0)
    api.record_run_outcome("b", "indoor", {script_id: _usage(errors=1, calls=2)}, 50.0, 52.0)
    assert api.record_run_outcome("c", "indoor", {script_id: _usage()}, 50.0, 52.0) == []
    assert any("crashed" in r for r in store.load_meta(script_id)["adoption_pending"])
    for project in ("d", "e"):
        api.record_run_outcome(project, "indoor", {script_id: _usage(timeouts=1)}, 50.0, 50.0)
    assert store.load_meta(script_id)["status"] == "candidate"
    api.record_run_outcome("f", "indoor", {script_id: _usage(errors=1)}, 50.0, 50.0)
    meta = store.load_meta(script_id)
    assert meta["status"] == "retired" and meta["consecutive_failures"] == 3
    assert (store.candidates_dir() / script_id / "script.py").is_file()  # retired, never deleted
    reply = api.handle_script_call("run_script", {"name": "thin_wall_fixer", "purpose": "Fix thin walls.",
                                                  "code": GOOD_SCRIPT}, _ctx())
    assert not reply["ok"] and "retired" in reply["error"]


def test_failing_script_calls_are_counted_and_an_adopted_script_can_retire() -> None:
    crashing = "def run(data, params):\n    return {'result': 1 / 0}\n"
    ctx = _ctx()
    reply = api.handle_script_call("run_script", {"name": "div", "purpose": "Divide.", "code": crashing}, ctx)
    assert not reply["ok"] and "ZeroDivisionError" in reply["error"] and "line 2" in reply["error"]
    script_id = reply["script_id"]
    assert ctx.usage[script_id]["errors"] == 1
    meta = store.load_meta(script_id)
    meta["status"] = "adopted"
    store.save_meta(meta)
    for project in ("a", "b", "c"):
        api.record_run_outcome(project, "indoor", ctx.usage, 50.0, 50.0)
    assert store.load_meta(script_id)["status"] == "retired"
    assert [spec["name"] for spec in api.script_tool_specs("indoor")] == ["run_script"]


# ------------------------------------------------------------------------------------------- adopted tools, library
def _adopt(code: str = GOOD_SCRIPT, name: str = "thin_wall_fixer", schema: dict | None = None) -> str:
    meta, _ = store.register_candidate("indoor", name, "Fix thin walls.", code, schema)
    meta["status"] = "adopted"
    meta["adopted_at"] = store.now_iso()
    store.save_meta(meta)
    return meta["id"]


def test_tools_appear_for_adopted_scripts_and_run_in_the_sandbox() -> None:
    _adopt(schema={"type": "object", "properties": {"min_thickness": {"type": "number"}}})
    specs = {spec["name"]: spec for spec in api.script_tool_specs("indoor")}
    assert set(specs) == {"run_script", "script_thin_wall_fixer"}
    assert specs["script_thin_wall_fixer"]["parameters"]["properties"]["min_thickness"]["type"] == "number"
    assert "Fix thin walls." in specs["script_thin_wall_fixer"]["description"]
    assert [spec["name"] for spec in api.script_tool_specs("outdoor")] == ["run_script"]
    reply = api.handle_script_call("script_thin_wall_fixer", {"min_thickness": 0.25}, _ctx())
    assert reply["ok"] and {edit["target"] for edit in reply["edits"]} == {"W001", "W002"}
    assert reply["status"] == "adopted"


def test_shipped_library_scripts_are_loaded_as_adopted(tmp_path: Path) -> None:
    lib = store.LIBRARY_DIR / "outdoor" / "count_elements"
    lib.mkdir(parents=True)
    (lib / "script.py").write_text("def run(data, params):\n    return {'result': len(data.get('elements', []))}\n",
                                   encoding="utf-8")
    (lib / "meta.json").write_text(json.dumps({"name": "count_elements", "purpose": "Count the elements.",
                                               "kind": "outdoor"}), encoding="utf-8")
    bad = store.LIBRARY_DIR / "outdoor" / "bad_one"
    bad.mkdir(parents=True)
    (bad / "script.py").write_text("import os\ndef run(data, params):\n    return {}\n", encoding="utf-8")
    names = [spec["name"] for spec in api.script_tool_specs("outdoor")]
    assert names == ["run_script", "script_count_elements"]
    reply = api.handle_script_call("script_count_elements", {}, _ctx(kind="outdoor"))
    assert reply["ok"] and reply["result"] == 2
    assert store.script_stats()["outdoor"]["adopted"] == 1


# --------------------------------------------------------------------------------------------------------- export
def test_export_scrubs_private_content(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    private = ("# measured on D:\\Projects\\villa_mueller\\cloud.ply by someone@example.com\n" + GOOD_SCRIPT)
    script_id = _adopt(private, "thin_wall_fixer")
    meta = store.load_meta(script_id)
    meta["purpose"] = "Fix thin walls (seen in C:\\Users\\someone\\villa)."
    meta["runs"] = [{"project": "0123456789abcdef0123", "accepted": 2, "rejected": 0, "delta": 1.5, "used": True}]
    store.save_meta(meta)
    with_path = _adopt("def run(data, params):\n    return {'result': 'C:/Users/someone/plan.json'}\n", "leaky")
    with_coordinate = _adopt("def run(data, params):\n    return {'result': 2683120.5}\n", "absolute")
    target = tmp_path / "export"
    written = api.export_adopted_to_repo(target)
    assert sorted(path.relative_to(target).as_posix() for path in written) == [
        "indoor/thin_wall_fixer/meta.json", "indoor/thin_wall_fixer/script.py"]
    code = (target / "indoor" / "thin_wall_fixer" / "script.py").read_text(encoding="utf-8")
    exported = json.loads((target / "indoor" / "thin_wall_fixer" / "meta.json").read_text(encoding="utf-8"))
    text = code + json.dumps(exported)
    for private_text in ("villa", "Projects", "example.com", "someone", "0123456789abcdef", "D:\\", "C:\\"):
        assert private_text not in text, private_text
    assert exported["stats"] == {"projects": 1, "runs": 1, "mean_delta": 1.5, "accepted_edits": 2, "rejected_edits": 0}
    assert "runs" not in {key for key in exported if key != "stats"} and "id" not in exported
    assert checker.check_code(code).ok
    assert store.load_meta(with_path)["status"] == store.load_meta(with_coordinate)["status"] == "adopted"
    # the exported library is loaded as adopted by a fresh installation
    monkeypatch.setenv("SAMCLOUD_AI_KNOWLEDGE_DIR", str(tmp_path / "fresh_install"))
    monkeypatch.setattr(store, "LIBRARY_DIR", target)
    assert "script_thin_wall_fixer" in [spec["name"] for spec in api.script_tool_specs("indoor")]


def test_export_without_target_never_writes_the_shipped_library_in_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    shipped = Path(store.__file__).resolve().parent.parent / "scripts_library"
    before = sorted(path.name for path in shipped.rglob("*"))
    _adopt()
    monkeypatch.delenv("SAMCLOUD_AI_SCRIPTS_LIBRARY_DIR", raising=False)
    written = agent_scripts.export_adopted_to_repo()
    assert written and all(shipped not in path.parents for path in written)
    assert sorted(path.name for path in shipped.rglob("*")) == before
    assert agent_scripts.script_counts() == {"candidate": 0, "adopted": 1, "retired": 0}


def test_scrub_text_redacts_project_names(monkeypatch: pytest.MonkeyPatch) -> None:
    text = store.scrub_text("seen in house_alpha_v2 at /home/user/x and \\\\server\\share", ["house_alpha_v2"])
    assert "house_alpha_v2" not in text and "/home/user" not in text and "server" not in text


# --------------------------------------------------------------------------------------------- end to end (fake)
def test_end_to_end_three_improving_runs_adopt_the_script_and_the_fourth_run_sees_the_tool() -> None:
    """A fake agent writes the same script in three project reviews; QA accepts its edits and the score improves,
    so it is adopted after the third run and offered as its own tool in the fourth."""

    def fake_review(project: str, before: float, after: float) -> tuple[list[str], list[str]]:
        ctx = _ctx(project)
        tools = [spec["name"] for spec in api.script_tool_specs("indoor")]
        if "script_thin_wall_fixer" in tools:
            reply = api.handle_script_call("script_thin_wall_fixer", {"min_thickness": 0.1}, ctx)
        else:
            reply = api.handle_script_call("run_script", {
                "name": "thin_wall_fixer", "purpose": "Set walls thinner than a minimum to that minimum.",
                "code": GOOD_SCRIPT, "params": {"min_thickness": 0.1},
                "params_schema": {"type": "object", "properties": {"min_thickness": {"type": "number"}}}}, ctx)
        assert reply["ok"], reply["error"]
        accepted = len(reply["edits"])  # the fake QA gate accepts every proposed edit
        api.note_qa_outcome(ctx, reply["script_id"], accepted, 0)
        adopted = api.record_run_outcome(project, "indoor", ctx.usage, before, after)
        return tools, adopted

    tools, adopted = fake_review("proj_1", 70.0, 72.0)
    assert tools == ["run_script"] and adopted == []
    assert fake_review("proj_2", 65.0, 66.5)[1] == []
    tools, adopted = fake_review("proj_3", 80.0, 81.0)
    assert "script_thin_wall_fixer" not in tools and len(adopted) == 1
    tools, adopted = fake_review("proj_4", 75.0, 76.0)
    assert "script_thin_wall_fixer" in tools and adopted == []
    meta = store.load_meta(adopted_id := store.adopted_scripts("indoor")[0]["id"])
    assert meta["status"] == "adopted" and len(meta["runs"]) == 4 and adopted_id
    assert agent_scripts.list_scripts("indoor")[0]["projects"] == 4


def test_runner_never_imports_samcloud() -> None:
    text = Path(sandbox.RUNNER_PATH).read_text(encoding="utf-8")
    assert "samcloud" not in text.replace("SAMcloud", "").replace("samcloud_script", "")
    assert sys.executable  # the sandbox uses the running interpreter (venv)


# ------------------------------------------------------------------------- run_script errors with a correction hint

def test_run_script_accepts_a_fenced_code_block_and_params_sent_as_json_text() -> None:
    fenced = "```python\n" + GOOD_SCRIPT.strip() + "\n```"
    reply = api.handle_script_call("run_script", {"name": "fenced", "purpose": "Fenced code.", "code": fenced,
                                                  "params": '{"min_thickness": 0.1}'}, _ctx())
    assert reply["ok"], reply["error"]
    assert [edit["target"] for edit in reply["edits"]] == ["W001"]


def test_run_script_tells_the_agent_how_to_fix_arguments_and_static_errors() -> None:
    bad_params = api.handle_script_call("run_script", {"name": "x", "purpose": "Params.", "code": GOOD_SCRIPT,
                                                       "params": "radius = 2 * 3"}, _ctx())
    assert not bad_params["ok"] and bad_params["error_kind"] == "arguments" and "params as an object" in bad_params["hint"]
    static = api.handle_script_call("run_script", {"name": "y", "purpose": "Builtin id.",
                                                   "code": "def run(data, params):\n    return {'result': id(data)}"}, _ctx())
    assert not static["ok"] and static["error_kind"] == "static"
    assert "item_id" in static["hint"] and "Define run(data, params)" in static["hint"]
    assert store.all_metas() == []


def test_run_script_description_names_the_snapshot_shape_and_the_forbidden_builtins() -> None:
    text = api.script_tool_specs("outdoor")[0]["description"]
    assert "data['elements'] is a list" in text and "row.get('points', [])" in text
    assert "no id/type/dir builtins" in text and "source characters" in text
