# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Self-learned tools: object types the model defines, proves and reuses (plus the sandbox of the script store).

Synthetic projects, a temporary library folder, fake providers: no GPU, no LLM, no real project."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from assistant_synthetic import FLOOR_Z, LEVEL_ID, make_project
from samcloud.assistant import review, review_depth, review_learning
from samcloud.assistant import settings as ai_settings
from samcloud.assistant.domains.base import TIER_FULL
from samcloud.assistant.domains.indoor import IndoorDomain
from samcloud.assistant.edits import Proposal
from samcloud.assistant.knowledge import paths
from samcloud.assistant.learned_tools import (
    DEFINE_TOOL, PLACE_TOOL, LearnedTools, Library, evaluate, export_trusted, instantiate, normalise_type)
from samcloud.assistant.providers.base import ToolCall
from samcloud.assistant.tools import ToolContext
from test_assistant_agent import FakeProvider, call, say

STAIR = {"name": "Treppenblock", "name_de": "Treppenblock", "name_en": "Stair block",
         "category": "building_part", "purpose": "straight stair block, steps as boxes",
         "params": {"w": {"min": 0.6, "max": 1.4, "default": 1.0}, "rise": {"min": 0.15, "max": 0.2, "default": 0.18},
                    "run": {"min": 0.25, "max": 0.32, "default": 0.28}},
         "recipe": [{"type": "box", "size": ["w", "run", "rise"], "at": [0, 0, 0]},
                    {"type": "box", "size": ["w", "run", "2 * rise"], "at": [0, "run", 0]},
                    {"type": "box", "size": ["w", "run", "3 * rise"], "at": [0, "2 * run", 0]}]}


@pytest.fixture(autouse=True)
def _private(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv(paths.ENV_KNOWLEDGE_DIR, str(tmp_path / "knowledge"))
    monkeypatch.setenv(paths.ENV_BASELINE_DIR, str(tmp_path / "base"))
    monkeypatch.delenv("SAMCLOUD_AI_REVIEW", raising=False)
    monkeypatch.setenv("SAMCLOUD_AI_SCRIPTS", "0")
    review_depth.clear()
    return tmp_path


def _settings(library: Path, **overrides: Any) -> ai_settings.AssistantSettings:
    return ai_settings.AssistantSettings(**{"enabled": True, "auto_review": True, "provider": "openai",
                                            "model": "fake-model", "cost_limit_request_usd": 0.0,
                                            "cost_limit_project_day_usd": 0.0, "review_batch_size": 6,
                                            "review_learned_dir": str(library), **overrides})


def _ctx(project: Path, settings: Any) -> ToolContext:
    domain = IndoorDomain(project, LEVEL_ID)
    base = domain.load_base()
    return ToolContext(plan=base, proposal=Proposal(base), tier=TIER_FULL, require_reason=True, domain=domain,
                       settings=settings, project=project, level_id=LEVEL_ID)


def _place(tools: LearnedTools, ctx: ToolContext, name: str = "treppenblock", **values: Any) -> Any:
    return tools.handler(ctx, ToolCall("p1", PLACE_TOOL, {"type": name, "values": values,
                                                           "placement": {"x": 3.0, "y": 3.6}, "reason": "stairs"}))


def test_object_type_is_defined_and_used_as_a_custom_element(tmp_path: Path) -> None:
    project = make_project(tmp_path, with_cloud=False)
    settings = _settings(tmp_path / "lib")
    tools = LearnedTools(project, LEVEL_ID, "indoor", settings, project_hash="p1", model="fake-model")
    assert [spec["name"] for spec in tools.tool_specs()] == [DEFINE_TOOL, PLACE_TOOL]
    defined = tools.handler(None, ToolCall("d1", DEFINE_TOOL, STAIR))
    assert not defined.error and json.loads(defined.content)["type"] == "treppenblock"
    ctx = _ctx(project, settings)
    placed = _place(tools, ctx, w=1.2)
    assert not placed.error, placed.content
    op = ctx.proposal.ops[0]
    assert op.op == "add_custom_element" and op.params["object_type"] == "treppenblock"
    item = ctx.proposal.plan.furniture[-1]
    assert len(item.solids) == 3 and item.z_max == pytest.approx(FLOOR_Z + 3 * 0.18)
    assert tools.uses["treppenblock"].placed == [item.id]
    # values outside the bounds and unsafe expressions are refused
    assert _place(tools, ctx, w=3.0).error
    assert evaluate("2 * (w - 0.1)", {"w": 1.0}) == pytest.approx(1.8)
    with pytest.raises(ValueError):
        evaluate("__import__('os').system('x')", {})
    with pytest.raises(ValueError):
        instantiate(normalise_type(STAIR, domain="indoor"), {"depth": 1.0})


def _finish(tools: LearnedTools, model: Any, delta: float = 1.0) -> dict[str, Any]:
    return tools.finish(model, score_before=60.0, score_after=60.0 + delta, photo_rows=[])


def test_a_proven_type_is_stored_with_its_manifest_and_promoted_after_two_projects(tmp_path: Path) -> None:
    library_dir = tmp_path / "lib"
    settings = _settings(library_dir)
    for number, project_hash in enumerate(("hash-a", "hash-b"), start=1):
        project = make_project(tmp_path / project_hash, with_cloud=False)
        tools = LearnedTools(project, LEVEL_ID, "indoor", settings, project_hash=project_hash, model="local-27b")
        if number == 1:
            tools.define(STAIR)
        ctx = _ctx(project, settings)
        assert not _place(tools, ctx).error
        block = _finish(tools, ctx.proposal.plan)
        if number == 1:
            assert block["created"] == 1 and block["stored"] == 1 and block["promoted"] == 0
        else:
            assert block["used_from_library"] == 1 and block["promoted"] == 1
    entries = Library(library_dir).entries()
    assert len(entries) == 1
    entry = entries[0]
    manifest = json.loads((library_dir / "types" / entry.id / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "trusted" and manifest["origin"]["model"] == "local-27b"
    assert manifest["origin"]["project"] == "hash-a" and len(manifest["hash"]) == 64 and manifest["version"] == 1
    assert [run["project"] for run in manifest["runs"]] == ["hash-a", "hash-b"]
    assert set(manifest["runs"][0]) >= {"domain", "placed", "kept", "taken_back", "score_delta", "seconds", "proven"}
    text = (library_dir / "types" / entry.id / "entry.json").read_text(encoding="utf-8")
    assert "tmp" not in text.lower() and str(tmp_path) not in text  # no paths, no names, only the definition
    exported = export_trusted(tmp_path / "export", settings)
    index = json.loads((tmp_path / "export" / "index.json").read_text(encoding="utf-8"))
    assert len(exported) == 3 and index["entries"][0]["name"] == "treppenblock"


def test_a_taken_back_type_is_not_stored_and_a_library_type_is_retired(tmp_path: Path) -> None:
    library_dir = tmp_path / "lib"
    settings = _settings(library_dir)
    project = make_project(tmp_path / "p", with_cloud=False)
    base = IndoorDomain(project, LEVEL_ID).load_base()
    tools = LearnedTools(project, LEVEL_ID, "indoor", settings, project_hash="h1")
    tools.define(STAIR)
    assert not _place(tools, _ctx(project, settings)).error
    block = _finish(tools, base)  # the guard took the element back: it is not in the final model
    assert block["stored"] == 0 and block["types"][0]["library"] == "not_stored" and not Library(library_dir).entries()
    # a stored candidate whose elements are taken back twice is retired
    tools = LearnedTools(project, LEVEL_ID, "indoor", settings, project_hash="h1")
    tools.define(STAIR)
    ctx = _ctx(project, settings)
    _place(tools, ctx)
    _finish(tools, ctx.proposal.plan)
    for project_hash in ("h2", "h3"):
        tools = LearnedTools(project, LEVEL_ID, "indoor", settings, project_hash=project_hash)
        _place(tools, _ctx(project, settings))
        block = _finish(tools, base)
    assert block["retired"] == 1 and Library(library_dir).entries()[0].status == "retired"
    assert Library(library_dir).offer("indoor") == []  # never offered again


def test_a_broken_library_entry_is_skipped_and_reported(tmp_path: Path) -> None:
    library_dir = tmp_path / "lib"
    settings = _settings(library_dir)
    project = make_project(tmp_path / "p", with_cloud=False)
    tools = LearnedTools(project, LEVEL_ID, "indoor", settings, project_hash="h1")
    tools.define(STAIR)
    ctx = _ctx(project, settings)
    _place(tools, ctx)
    _finish(tools, ctx.proposal.plan)
    entry = Library(library_dir).entries()[0]
    path = library_dir / "types" / entry.id / "entry.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["recipe"][0]["size"] = ["w", "run", "0.9"]  # changed outside SAMcloud: the hash no longer matches
    path.write_text(json.dumps(data), encoding="utf-8")
    (library_dir / "types" / "junk").mkdir()
    library = Library(library_dir)
    assert library.entries() == []
    reasons = {row["entry"]: row["why"] for row in library.skipped}
    assert "hash mismatch" in reasons[entry.id] and "missing" in reasons["junk"]
    fresh = LearnedTools(project, LEVEL_ID, "indoor", settings)
    assert "The library is empty" in fresh.tool_specs()[1]["description"]


def test_the_sandbox_refuses_files_and_network_also_for_library_scripts(tmp_path: Path,
                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.assistant.scripts import api, store

    monkeypatch.setenv("SAMCLOUD_AI_SCRIPTS", "1")
    from samcloud.assistant.scripts.sandbox import run_sandboxed

    target = str(tmp_path / "leak.txt").replace("\\", "/")
    for code in (f"def run(data, params):\n    open('{target}', 'w').write('x')\n    return {{'result': 1}}\n",
                 "import socket\ndef run(data, params):\n    return {'result': 1}\n"):
        meta, _state = store.register_candidate("indoor", "leaky", "a library entry that tries to leak", code)
        meta["status"], meta["source"] = store.STATUS_ADOPTED, "library"
        store.save_meta(meta)
        ctx = api.ScriptContext(kind="indoor", scope=LEVEL_ID, project_hash="h", data={})
        outcome = api.handle_script_call(api.adopted_tool_name(meta), {}, ctx)
        assert not outcome["ok"] and outcome.get("error_kind") == "static"
        assert not run_sandboxed(code, {}, {}).ok
        meta["status"] = store.STATUS_RETIRED
        store.save_meta(meta)
    assert not Path(target).exists()


@pytest.mark.parametrize("provider_name", ["ollama", "claude_code"])
def test_the_next_run_offers_the_library_type_and_uses_it(provider_name: str, tmp_path: Path,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    library_dir = tmp_path / "lib"
    settings = _settings(library_dir, provider=provider_name)
    first = make_project(tmp_path / "first", with_cloud=False)
    tools = LearnedTools(first, LEVEL_ID, "indoor", settings, project_hash="earlier")
    tools.define(STAIR)
    ctx = _ctx(first, settings)
    _place(tools, ctx)
    _finish(tools, ctx.proposal.plan)  # stored as candidate by an earlier run

    project = make_project(tmp_path / "next", with_cloud=False)
    provider = FakeProvider([call(PLACE_TOOL, type="treppenblock", values={"w": 0.9}, placement={"x": 3.0, "y": 3.6},
                                  reason="stair block as in the photos"), say("done")] + [say("done")] * 30)
    monkeypatch.setattr("samcloud.assistant.providers.base.get_provider", lambda name, s, creds: provider)
    monkeypatch.setattr(review, "_free_vram_gb", lambda: None)
    monkeypatch.setattr(review_learning, "_quality", lambda: None)
    creds = {"ollama_url": "http://127.0.0.1:9"} if provider_name == "ollama" else {"claude_oauth_token": "x"}
    report = review.run_review(project, LEVEL_ID, kind="indoor", settings=settings, creds=creds,
                               logger=lambda _m: None)

    offered = [spec for request in provider.tools_seen for spec in request]
    assert PLACE_TOOL in offered and DEFINE_TOOL in offered
    plan = IndoorDomain(project, LEVEL_ID).load_base()
    assert any((item.fit or {}).get("custom", {}).get("object_type") == "treppenblock" for item in plan.furniture)
    block = report.learned_tools
    assert block["used_from_library"] == 1 and block["types"][0]["source"] == "library"
    assert block["types"][0]["kept"] == 1 and block["types"][0]["library"] in ("updated", "promoted")
    assert Library(library_dir).entries()[0].status == "trusted"  # second project with a proven run
