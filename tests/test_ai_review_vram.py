# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""GPU memory and Ollama context of the automatic AI review, fresh reruns and console encodings.

Covers: gpu_plan counting the memory this process can release and the memory of models Ollama holds, the GPU-adaptive
num_ctx, unloading the Ollama model after the review step (also after a failure), GPU release before the review,
the fresh mode that undoes only earlier automatic-review edits, the CLI flags of the three entry points and the
lenient decoding of console tool output. Ollama, nvidia-smi and torch are always faked.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from assistant_synthetic import LEVEL_ID, make_project
from samcloud.assistant import review
from samcloud.assistant.providers import ollama as ollama_module
from samcloud.assistant.providers.base import ModelInfo
from samcloud.assistant.providers.ollama import (
    OllamaProvider,
    kv_bytes_per_token,
    plan_num_ctx,
    vram_need_gb,
)
from samcloud.core import gpu_memory
from samcloud.dxf import ai_review, jobs

GB = 1024 ** 3
QWEN_SIZE = int(16.22 * GB)  # file size of qwen3.5:27b (Q4_K_M) as Ollama reports it
QWEN_INFO = {"qwen35.block_count": 64, "qwen35.full_attention_interval": 4, "qwen35.attention.head_count": 24,
             "qwen35.attention.head_count_kv": [4] * 64, "qwen35.attention.key_length": 256,
             "qwen35.attention.value_length": 256, "qwen35.embedding_length": 5120,
             "qwen35.vision.block_count": 27, "qwen35.vision.attention.head_count": 16}


def _models() -> list[ModelInfo]:
    return [ModelInfo("qwen3.5:27b", True, True, size_bytes=QWEN_SIZE, context_length=262144),
            ModelInfo("ministral-3:14b", True, True, size_bytes=int(8.46 * GB), context_length=262144),
            ModelInfo("big:cloud", True, True, remote=True)]


# ------------------------------------------------------------------------------------------------ releasable memory


def test_free_vram_counts_the_memory_this_process_can_release(monkeypatch: pytest.MonkeyPatch) -> None:
    # the demo run: nvidia-smi showed 1.3 GB free while the job process held ~19 GB in torch's cache
    monkeypatch.setattr(gpu_memory, "gpu_free_gb", lambda: 1.3)
    monkeypatch.setattr(gpu_memory, "releasable_gb", lambda: 19.4)
    free = review._free_vram_gb()
    assert free == pytest.approx(20.7)
    model, photos, note = review.gpu_plan(None, "qwen3.5:27b", _models(), free, {})
    assert (model, photos, note) == ("qwen3.5:27b", True, "")
    # without counting the releasable memory the same situation fell back to points only
    model, photos, note = review.gpu_plan(None, "qwen3.5:27b", _models(), 1.3, {})
    assert photos is False and note


def test_free_vram_unknown_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gpu_memory, "gpu_free_gb", lambda: None)
    assert review._free_vram_gb() is None
    assert review.gpu_plan(None, "qwen3.5:27b", _models(), None, {})[:2] == ("qwen3.5:27b", True)


def test_gpu_plan_counts_models_ollama_holds() -> None:
    # 4 GB free, but Ollama holds gemma (16 GB) idle: it evicts it when loading the review model
    assert review.gpu_plan(None, "qwen3.5:27b", _models(), 4.0, {"gemma4:26b": 16.8})[:2] == ("qwen3.5:27b", True)
    assert review.gpu_plan(None, "qwen3.5:27b", _models(), 4.0, {})[1] is False
    # the legacy set form: a loaded model counts as fitting
    assert review.gpu_plan(None, "qwen3.5:27b", _models(), 4.0, {"qwen3.5:27b"})[:2] == ("qwen3.5:27b", True)
    assert review.gpu_plan(None, "big:cloud", _models(), 0.5, {})[:2] == ("big:cloud", True)


def test_gpu_plan_never_switches_to_a_smaller_model() -> None:
    model, fits, note = review.gpu_plan(None, "qwen3.5:27b", _models(), 14.0, {})
    assert (model, fits) == ("qwen3.5:27b", False) and "ministral" not in note and "16384" in note


class _FakeCuda:
    def __init__(self, reserved: float, allocated: float) -> None:
        self.reserved, self.allocated, self.emptied = reserved, allocated, 0

    def is_available(self) -> bool:
        return True

    def is_initialized(self) -> bool:
        return True

    def device_count(self) -> int:
        return 1

    def memory_reserved(self, _device: int = 0) -> float:
        return self.reserved

    def memory_allocated(self, _device: int = 0) -> float:
        return self.allocated

    def synchronize(self) -> None:
        pass

    def empty_cache(self) -> None:
        self.emptied += 1
        self.reserved = self.allocated

    def ipc_collect(self) -> None:
        pass


def test_release_cuda_memory_with_a_fake_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    cuda = _FakeCuda(19.0 * GB, 0.5 * GB)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.setattr(gpu_memory, "gpu_free_gb", lambda: 1.3 if cuda.emptied == 0 else 19.8)
    assert gpu_memory.releasable_gb() == pytest.approx(18.5)
    result = gpu_memory.release_cuda_memory()
    assert cuda.emptied == 1 and result["released_gb"] == pytest.approx(18.5)
    assert result["free_before_gb"] == 1.3 and result["free_after_gb"] == 19.8
    text = gpu_memory.describe_release(result)
    assert "1.3 GB free" in text and "released 18.5 GB" in text and "now 19.8 GB free" in text


def test_gpu_memory_by_process_from_the_windows_counters(monkeypatch: pytest.MonkeyPatch) -> None:
    lines = [r"\\pc\gpu process memory(pid_13964_luid_0x0_0x1430e_phys_0)\dedicated usage|21797666816",
             r"\\pc\gpu process memory(pid_13964_luid_0x0_0x1430e_phys_0)\shared usage|1116691496",
             r"\\pc\gpu process memory(pid_35340_luid_0x0_0x1430e_phys_0)\dedicated usage|5025365606",
             "garbage line"]
    monkeypatch.setattr(gpu_memory.sys, "platform", "win32")
    monkeypatch.setattr(gpu_memory.subprocess, "run", lambda *_a, **k: SimpleNamespace(stdout="\n".join(lines)))
    processes = gpu_memory.gpu_process_usage()
    assert [item["pid"] for item in processes] == [13964, 35340]
    assert processes[0]["dedicated_gb"] == pytest.approx(20.3, abs=0.01) and processes[0]["shared_gb"] == pytest.approx(1.04, abs=0.01)
    assert "(+1.0 GB in system RAM)" in gpu_memory.describe_processes(processes)
    monkeypatch.setattr(gpu_memory.sys, "platform", "linux")
    assert gpu_memory.gpu_process_usage() is None


def test_no_torch_means_nothing_to_release(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setattr(gpu_memory, "gpu_free_gb", lambda: 20.0)
    assert gpu_memory.torch_memory() is None and gpu_memory.releasable_gb() == 0.0
    result = gpu_memory.release_cuda_memory()
    assert result["released_gb"] == 0.0 and "holds no CUDA memory" in gpu_memory.describe_release(result)


# ------------------------------------------------------------------------------------------------ adaptive num_ctx


def test_kv_cache_estimate_from_the_architecture() -> None:
    assert kv_bytes_per_token(QWEN_INFO) == 16 * 4 * 512 * 2  # 1 of 4 layers full attention (hybrid)
    mistral = {"mistral3.block_count": 40, "mistral3.attention.head_count": 32, "mistral3.attention.head_count_kv": 8,
               "mistral3.attention.key_length": 128, "mistral3.attention.value_length": 128}
    assert kv_bytes_per_token(mistral) == 40 * 8 * 256 * 2
    gemma = {"gemma4.block_count": 6, "gemma4.attention.head_count": 16, "gemma4.attention.head_count_kv": [8, 8, 8, 8, 8, 2],
             "gemma4.attention.key_length": 512, "gemma4.attention.value_length": 512,
             "gemma4.attention.sliding_window_pattern": [True, True, True, True, True, False]}
    assert kv_bytes_per_token(gemma) == 2 * 1024 * 2  # only the full-attention layer grows with the context
    assert kv_bytes_per_token({}) is None and kv_bytes_per_token(None) is None


def test_measured_profile_of_qwen() -> None:
    # measured in a real review at 64k: 20.3 GB dedicated + 1.04 GB spilled to system RAM = 21.34 GB
    assert vram_need_gb("qwen3.5:27b", QWEN_SIZE, 65536) == pytest.approx(21.34, abs=0.05)
    assert vram_need_gb("qwen3.5:27b", QWEN_SIZE, 32768) == pytest.approx(19.32, abs=0.05)
    assert vram_need_gb("qwen3.5:27b", QWEN_SIZE, 131072) > 24.56  # 128k cannot fit a 24 GB card
    assert vram_need_gb("other:7b", 4 * GB, 32768, 32768) > 4.6  # generic: size + runtime + KV x safety


@pytest.mark.parametrize(("free", "expected", "fits"), [
    (22.6, 65536, True),   # desktop ~1.4 GB and nothing else on the GPU: the maximum
    (22.1, 57344, True),   # the real run: 22.1 GB free at the review start
    (21.3, 40960, True),   # desktop ~2.3 GB
    (20.5, 32768, True),   # desktop ~3 GB
    (19.0, 16384, False),  # not even the floor: the caller falls back
])
def test_adaptive_num_ctx(free: float, expected: int, fits: bool) -> None:
    plan = plan_num_ctx("qwen3.5:27b", QWEN_SIZE, free, model_max=262144, num_ctx_min=16384, num_ctx_max=65536,
                        reserve_gb=1.0)
    assert (plan.num_ctx, plan.fits, plan.source) == (expected, fits, "vram")
    assert plan.num_ctx % 8192 == 0


def test_adaptive_num_ctx_manual_unknown_and_model_maximum() -> None:
    assert plan_num_ctx("qwen3.5:27b", QWEN_SIZE, 21.3, num_ctx="40000", num_ctx_max=65536).source == "manual"
    assert plan_num_ctx("qwen3.5:27b", QWEN_SIZE, 21.3, num_ctx="40000").num_ctx == 40000
    unknown = plan_num_ctx("qwen3.5:27b", QWEN_SIZE, None, model_max=262144, num_ctx_max=65536)
    assert (unknown.num_ctx, unknown.source) == (65536, "unknown")
    small = plan_num_ctx("tiny:1b", 1 * GB, 22.0, model_max=8192, num_ctx_min=16384, num_ctx_max=65536)
    assert small.num_ctx == 8192 and small.fits
    text = plan_num_ctx("qwen3.5:27b", QWEN_SIZE, 22.6, model_max=262144, num_ctx_max=65536).describe("qwen3.5:27b", True)
    assert text.startswith("Ollama qwen3.5:27b, num_ctx 65536, photos on, 21.3 GB of 22.6 GB free")


class _FakeOllama:
    """Fakes http_json of the Ollama adapter (show / ps / chat / generate)."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, str, dict[str, Any] | None]] = []
        self.loaded = [{"name": "gemma4:26b", "size": int(17 * GB), "size_vram": int(17 * GB), "context_length": 32768}]

    def __call__(self, method: str, url: str, *, body: dict[str, Any] | None = None, timeout: float = 0.0, **_k: Any) -> Any:
        self.requests.append((method, url, body))
        if url.endswith("/api/show"):
            return {"capabilities": ["completion", "vision", "tools", "thinking"], "model_info": {
                **QWEN_INFO, "qwen35.context_length": 262144}, "details": {"parameter_size": "27.8B"}}
        if url.endswith("/api/ps"):
            return {"models": self.loaded}
        if url.endswith("/api/generate"):
            return {"done": True, "done_reason": "unload"}
        if url.endswith("/api/chat"):
            return {"message": {"role": "assistant", "content": "ok"}, "done_reason": "stop", "prompt_eval_count": 10,
                    "eval_count": 2}
        raise AssertionError(url)


def test_provider_plan_context_fixes_num_ctx_for_every_request(monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.assistant.providers.base import ChatMessage

    fake = _FakeOllama()
    monkeypatch.setattr(ollama_module, "http_json", fake)
    provider = OllamaProvider("http://127.0.0.1:11434", num_ctx="auto", num_ctx_max=65536)
    assert provider.kv_bytes_per_token("qwen3.5:27b") == 65536
    assert provider.loaded_models() == {"gemma4:26b": {"size_gb": 17.0, "vram_gb": 17.0, "num_ctx": 32768}}
    plan = provider.plan_context("qwen3.5:27b", free_gb=21.3, size_bytes=QWEN_SIZE, num_ctx_min=16384, reserve_gb=1.0)
    assert plan.num_ctx == 40960
    assert provider.context_window_for(provider.model_info("qwen3.5:27b")) == 40960
    provider.chat([ChatMessage("user", "hi")], [], model="qwen3.5:27b", max_tokens=512, timeout=5)
    provider.chat([ChatMessage("user", "hi again")], [], model="qwen3.5:27b", max_tokens=512, timeout=5)
    sent = [body["options"]["num_ctx"] for method, url, body in fake.requests if url.endswith("/api/chat")]
    assert sent == [40960, 40960]  # stable: no reload between requests
    assert provider.unload("qwen3.5:27b") is True
    assert fake.requests[-1][2] == {"model": "qwen3.5:27b", "keep_alive": 0}
    assert provider.context_window_for(provider.model_info("qwen3.5:27b")) == 65536  # plan dropped after the unload


def test_unload_never_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_a: Any, **_k: Any) -> Any:
        raise OSError("down")

    monkeypatch.setattr(ollama_module, "http_json", broken)
    provider = OllamaProvider("http://127.0.0.1:11434")
    assert provider.unload("qwen3.5:27b") is False and provider.unload("") is False
    assert provider.loaded_models() == {}


def test_context_plan_at_the_review_call_site(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeOllama()
    monkeypatch.setattr(ollama_module, "http_json", fake)
    provider = OllamaProvider("http://127.0.0.1:11434", num_ctx_max=65536)
    settings = SimpleNamespace(ollama_num_ctx_min=16384, ollama_num_ctx_max=65536, ollama_vram_reserve_gb=1.0)
    # 5.5 GB free + gemma (17 GB) that Ollama evicts = 22.5 GB available -> 64k
    plan = review.ollama_context_plan(provider, "qwen3.5:27b", _models(), 5.5, {"gemma4:26b": 17.0}, settings)
    assert plan.num_ctx == 65536 and plan.fits
    remote = OllamaProvider("http://192.168.1.20:11434", num_ctx_max=65536)
    monkeypatch.setattr(remote, "_model_max", lambda _model: 262144)
    assert review.ollama_context_plan(remote, "qwen3.5:27b", _models(), 4.5, {}, settings).source == "unknown"
    assert review.ollama_context_plan(SimpleNamespace(), "qwen3.5:27b", _models(), 4.5, {}, settings) is None


def test_review_budget_grows_with_the_context() -> None:
    from samcloud.assistant.settings import AssistantSettings

    class Window:
        def __init__(self, window: int) -> None:
            self.window = window

        def context_window_for(self, info: Any) -> int:
            return self.window

    settings = AssistantSettings(review_batch_size=6, review_batch_size_max=10)
    small, large = (review.review_budget(Window(window), ModelInfo("m"), settings) for window in (32768, 65536))
    assert small["batch_size"] < large["batch_size"] <= 10
    assert large["photos_per_batch"] > small["photos_per_batch"]
    assert large["context_tokens"] == 65536


# ------------------------------------------------------------------------------------------------ the pipeline step


class _StepReview(types.ModuleType):
    def __init__(self, result: Any) -> None:
        super().__init__("samcloud.assistant.review")
        self.result = result
        self.REPORT_SOURCE = "ai_review"

    def review_settings_active(self, settings: Any = None, creds: Any = None) -> tuple[bool, str]:
        return True, ""

    def setup_hint(self, settings: Any, creds: Any) -> None:
        return None

    def last_gpu_plan(self, project_dir: Any, scope: str) -> dict[str, Any]:
        return {"num_ctx": 65536, "need_gb": 20.05, "free_gb": 21.3, "fits": True, "source": "vram"}

    def run_review(self, project_dir: Path, scope: str, **_k: Any) -> Any:
        if isinstance(self.result, BaseException):
            raise self.result
        return SimpleNamespace(to_dict=lambda: dict(self.result))


@pytest.fixture
def step_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    monkeypatch.delenv("SAMCLOUD_AI_REVIEW_STEP", raising=False)
    monkeypatch.delenv("SAMCLOUD_AI_REVIEW", raising=False)
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    calls: dict[str, Any] = {"unload": [], "gpu": 0, "undo": []}
    monkeypatch.setattr(ai_review, "resolve_settings",
                        lambda **_k: SimpleNamespace(provider="ollama", model="qwen3.5:27b", review_timeout_s=0))
    monkeypatch.setattr(ai_review, "unload_ollama", lambda settings, model, logger=None: (calls["unload"].append(model), True)[1])

    def fake_gpu(settings: Any, logger: Any = None) -> dict[str, Any]:
        calls["gpu"] += 1
        return {"released_gb": 18.9, "free_before_gb": 1.3, "free_after_gb": 20.2}

    monkeypatch.setattr(ai_review, "prepare_gpu", fake_gpu)
    monkeypatch.setattr(ai_review, "undo_review_edits",
                        lambda project, scope, kind, logger=None: (calls["undo"].append(scope), {"undone": 3, "kept_user_edits": 1})[1])
    return calls


def _install(monkeypatch: pytest.MonkeyPatch, result: Any) -> None:
    import samcloud.assistant as package

    fake = _StepReview(result)
    monkeypatch.setitem(sys.modules, "samcloud.assistant.review", fake)
    monkeypatch.setattr(package, "review", fake, raising=False)


def test_step_releases_the_gpu_before_and_unloads_after(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                       step_env: dict[str, Any]) -> None:
    _install(monkeypatch, {"status": "ok", "provider": "ollama", "model": "qwen3.5:27b", "photos_used": 12})
    lines: list[str] = []
    report = ai_review.run_review_step(tmp_path, LEVEL_ID, "indoor", ai_review=True, logger=lines.append, poll_seconds=0.02)
    assert step_env["gpu"] == 1 and step_env["unload"] == ["qwen3.5:27b"] and step_env["undo"] == []
    assert report["ollama_unloaded"] is True and report["gpu"]["released_gb"] == 18.9
    assert report["ollama_context"]["num_ctx"] == 65536 and "undone_edits" not in report


def test_step_unloads_also_after_a_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step_env: dict[str, Any]) -> None:
    _install(monkeypatch, RuntimeError("model crashed"))
    report = ai_review.run_review_step(tmp_path, LEVEL_ID, "indoor", ai_review=True, logger=lambda _t: None, poll_seconds=0.02)
    assert report["status"] == "failed" and step_env["unload"] == ["qwen3.5:27b"]


def test_fresh_step_undoes_first_and_implies_the_review(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                        step_env: dict[str, Any]) -> None:
    _install(monkeypatch, {"status": "ok", "provider": "ollama", "model": "qwen3.5:27b"})
    lines: list[str] = []
    report = ai_review.run_review_step(tmp_path, LEVEL_ID, "indoor", logger=lines.append, poll_seconds=0.02, fresh=True)
    assert step_env["undo"] == [LEVEL_ID] and report["undone_edits"] == 3
    assert any("3 earlier AI review edits undone" in line and "1 user edits kept" in line for line in lines)
    # off for this run wins over fresh: nothing is undone
    report = ai_review.run_review_step(tmp_path, LEVEL_ID, "indoor", ai_review=False, logger=lambda _t: None, fresh=True)
    assert report["status"] == "skipped" and step_env["undo"] == [LEVEL_ID]


def test_step_with_a_cloud_provider_neither_releases_nor_unloads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    monkeypatch.delenv("SAMCLOUD_AI_REVIEW_STEP", raising=False)
    monkeypatch.setattr(ai_review, "resolve_settings",
                        lambda **_k: SimpleNamespace(provider="claude_code", model="claude-opus-5-5", review_timeout_s=0))
    monkeypatch.setattr(gpu_memory, "release_cuda_memory", lambda: calls.append("release") or {})
    _install(monkeypatch, {"status": "ok", "provider": "claude_code", "model": "claude-opus-5-5"})
    report = ai_review.run_review_step(tmp_path, LEVEL_ID, "indoor", ai_review=True, logger=lambda _t: None, poll_seconds=0.02)
    assert calls == [] and "ollama_unloaded" not in report and "gpu" not in report


def test_unload_ollama_uses_the_configured_server(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    fake = _FakeOllama()
    monkeypatch.setattr(ollama_module, "http_json", fake)
    from samcloud.assistant.settings import AssistantSettings

    # inside the test suite nothing reaches the (shared, real) Ollama server unless a test fakes it explicitly
    monkeypatch.delenv(ai_review.ENV_TEST_ALLOW_UNLOAD, raising=False)
    assert ai_review.unload_ollama(AssistantSettings(provider="ollama"), "qwen3.5:27b") is False and fake.requests == []
    monkeypatch.setenv(ai_review.ENV_TEST_ALLOW_UNLOAD, "1")
    assert ai_review.unload_ollama(AssistantSettings(provider="ollama"), "qwen3.5:27b") is True
    assert fake.requests[-1][1].endswith("/api/generate") and fake.requests[-1][2]["keep_alive"] == 0
    assert ai_review.unload_ollama(AssistantSettings(provider="claude_code"), "x") is False


# ------------------------------------------------------------------------------------------------ fresh: History


def test_undo_review_edits_keeps_user_edits(tmp_path: Path) -> None:
    from samcloud.assistant.edits import EditOp, Proposal
    from samcloud.assistant.history import History
    from samcloud.assistant.paths import plan_model_path
    from samcloud.bim.plan_model import load_plan_model

    project = make_project(tmp_path, with_cloud=False)

    def accept(op: EditOp, source: str | None) -> str:
        proposal = Proposal(load_plan_model(plan_model_path(project, LEVEL_ID)))
        proposal.apply(op)
        return History.load(project, LEVEL_ID).accept_with_report(proposal, prompt="t", provider="ollama", model="m",
                                                                 source=source).edit_id

    review_move = accept(EditOp("move_wall", "W005", {"offset_m": 0.04}), "ai_review")
    user_rename = accept(EditOp("rename_room", "R002", {"name": "Gast", "name_en": "Guest room"}), None)
    review_rename = accept(EditOp("rename_room", "R001", {"name": "Küche"}), "ai_review")
    script = accept(EditOp("set_wall_thickness", "W005", {"thickness_m": 0.15}), "scripts_tournament")
    result = ai_review.undo_review_edits(project, LEVEL_ID, "indoor")
    assert result == {"undone": 3, "failed": 0, "kept_user_edits": 1}
    statuses = {record["id"]: record["status"] for record in History.load(project, LEVEL_ID).edits()}
    assert statuses == {review_move: "undone", user_rename: "active", review_rename: "undone", script: "undone"}
    plan = load_plan_model(plan_model_path(project, LEVEL_ID))
    assert [room.name for room in plan.rooms] == ["Wohnen", "Gast"]
    wall = next(item for item in plan.walls if item.id == "W005")
    assert wall.centreline[0][0] == pytest.approx(4.0)
    # nothing is deleted: the edits file still lists every edit; a second call has nothing left to undo
    assert ai_review.undo_review_edits(project, LEVEL_ID, "indoor")["undone"] == 0


def test_undo_review_edits_without_history_or_project(tmp_path: Path) -> None:
    project = make_project(tmp_path, with_cloud=False)
    assert ai_review.undo_review_edits(project, LEVEL_ID, "indoor") == {"undone": 0, "failed": 0, "kept_user_edits": 0}
    assert ai_review.undo_review_edits(tmp_path / "missing", "level_9", "indoor")["undone"] == 0


# ------------------------------------------------------------------------------------------------ CLI flags


def test_jobs_cli_and_runner_pass_the_fresh_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.dxf import job_runner

    args = SimpleNamespace(ai_review=None, ai_provider=None, ai_model=None, ai_review_fresh="1")
    assert jobs._cli_review_kwargs(args) == {"ai_review_fresh": True}
    assert "ai_review_fresh" not in jobs._cli_review_kwargs(SimpleNamespace(ai_review_fresh="0"))
    commands: list[list[str]] = []

    class FakePopen:
        def __init__(self, command: list[str], **_kwargs: Any) -> None:
            commands.append(command)

    monkeypatch.setattr(job_runner.subprocess, "Popen", FakePopen)
    runner = job_runner.DxfJobRunner(tmp_path)
    monkeypatch.setattr(runner, "is_running", lambda: False)
    runner.start("run_all", las=tmp_path / "c.las", level=LEVEL_ID, ai_review=True, ai_review_fresh=True)
    assert commands[-1][commands[-1].index("--ai-review-fresh") + 1] == "1"
    runner.start("run_all", las=tmp_path / "c.las", level=LEVEL_ID)
    assert "--ai-review-fresh" not in commands[-1]
    runner.start("export", las=tmp_path / "c.las", level=LEVEL_ID, ai_review_fresh=True)
    assert "--ai-review-fresh" not in commands[-1]


def test_auto_dxf_cli_passes_fresh(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from samcloud.engine import auto_dxf

    seen: dict[str, Any] = {}
    monkeypatch.setattr(auto_dxf, "run_auto_dxf", lambda project, **kwargs: (seen.update(kwargs), {"status": "completed"})[1])
    assert auto_dxf.main(["--project", str(tmp_path), "--ai-review", "1", "--ai-review-fresh", "1"]) == 0
    assert seen["ai_review_fresh"] is True and seen["ai_review"] is True
    started: list[dict[str, Any]] = []

    class Runner:
        def start(self, action: str, **kwargs: Any) -> Any:
            started.append(kwargs)
            return SimpleNamespace(wait=lambda: 0)

    auto_dxf._run_job(Runner(), "run_all", tmp_path / "c.las", "indoor", "combined", LEVEL_ID,
                      review={"ai_review": True, "ai_provider": None, "ai_model": None, "ai_review_fresh": True})
    assert started[-1]["ai_review_fresh"] is True
    auto_dxf._run_job(Runner(), "run_all", tmp_path / "c.las", "indoor", "combined", LEVEL_ID,
                      review={"ai_review": None, "ai_provider": None, "ai_model": None, "ai_review_fresh": None})
    assert "ai_review_fresh" not in started[-1]


def test_indoor_run_all_fresh_ignores_the_stamp_and_reaches_the_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import logging

    monkeypatch.delenv("SAMCLOUD_AI_REVIEW_STEP", raising=False)
    monkeypatch.delenv("SAMCLOUD_AI_REVIEW", raising=False)
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    project = tmp_path / "proj"
    (project / "reports").mkdir(parents=True)
    calls: list[str] = []
    state = SimpleNamespace(mode_override=None, segment_source="combined",
                            levels=[{"id": LEVEL_ID, "name": "EG", "floor_z": 0.0, "ceiling_z": 2.5, "checked": True}])
    monkeypatch.setattr(jobs, "load_state", lambda _project: state)
    monkeypatch.setattr(jobs, "read_las_info", lambda *_a, **_k: SimpleNamespace(mode="indoor"))
    monkeypatch.setattr(jobs, "workflow_step_status", lambda *_a: {"ortho": "ok", "segment": "ok", "clean_plan": "ok"})
    monkeypatch.setattr(jobs, "refine_openings_status", lambda *_a: "fresh")
    monkeypatch.setattr(jobs, "ifc_export_status", lambda *_a: "missing")
    for name in ("run_ortho", "run_segment", "run_clean_plan", "run_refine_openings", "run_export", "run_export_ifc"):
        monkeypatch.setattr(jobs, name, lambda *_a, _n=name, **_k: calls.append(_n))
    monkeypatch.setattr(ai_review, "review_is_current", lambda *_a, **_k: True)  # the stamp says "already reviewed"
    seen: dict[str, Any] = {}
    monkeypatch.setattr(ai_review, "run_review_step", lambda *a, **k: (seen.update(k), {"status": "ok", "line": "x"})[1])
    jobs.run_all(project, project / "c.las", LEVEL_ID, lambda *_a: None, SimpleNamespace(is_cancelled=lambda: False),
                 logging.getLogger("t"), ai_review_fresh=True)
    assert seen.get("fresh") is True
    seen.clear()
    jobs.run_all(project, project / "c.las", LEVEL_ID, lambda *_a: None, SimpleNamespace(is_cancelled=lambda: False),
                 logging.getLogger("t"))
    assert seen == {}  # without fresh, the up-to-date stamp skips the review


def test_drone_fresh_reruns_the_review_and_rebuilds_the_scene(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.drone import run_environment as env

    executed: list[str] = []
    handlers = {name: (lambda project, out, cfg, cache, _n=name: (executed.append(_n), {})[1]) for name in env.STEPS}
    monkeypatch.setattr(env, "HANDLERS", handlers)
    monkeypatch.setattr(env, "_step_export", lambda project, out, cfg, cache, cad_only=False: (executed.append("export"), {})[1])
    monkeypatch.setattr(env, "_step_report", lambda *a, **k: (executed.append("report"), {})[1])
    monkeypatch.setattr(env, "_apply_boundary", lambda *a, **k: None)
    rebuilt: list[bool] = []
    monkeypatch.setattr(env, "build_scene_outputs", lambda project, cfg, cache: (rebuilt.append(True), ("scene", "dxf", []))[1])
    seen: list[dict[str, Any]] = []

    def fake_step(project: Any, scope: str, kind: str, **kwargs: Any) -> dict[str, Any]:
        seen.append(kwargs)
        return {"status": "no_changes", "applied_edits": 0, "undone_edits": 4 if kwargs.get("fresh") else 0, "line": "x"}

    monkeypatch.setattr(ai_review, "run_review_step", fake_step)
    monkeypatch.setattr(ai_review, "record_in_run_summary", lambda *_a, **_k: None)
    project = tmp_path / "drone"
    project.mkdir()
    env.run_environment(project, config={}, resume=False)
    assert rebuilt == [] and seen[-1]["fresh"] is False
    (project / "products" / "environment" / "cache" / "scene.pkl").write_bytes(b"checkpoint")  # the real scene step writes it
    executed.clear()
    result = env.run_environment(project, config={}, resume=True, ai_review_fresh=True)
    assert seen[-1]["fresh"] is True and seen[-1]["ai_review"] is True
    assert rebuilt == [True] and result["steps"]["ai_review"]["outputs"]["undone_edits"] == 4
    assert "export" in executed  # the resumed run re-exports the rebuilt scene


# ------------------------------------------------------------------------------------------------ encoding


def test_tasklist_output_in_the_console_code_page_is_decoded_leniently(monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.dxf import job_runner

    seen: dict[str, Any] = {}

    def fake_run(command: list[str], **kwargs: Any) -> Any:
        seen.update(kwargs)
        raw = b"INFORMATION: Es werden keine Aufgaben mit den angegebenen Kriterien ausgef\x81hrt.\r\n"
        return SimpleNamespace(stdout=raw.decode(kwargs["encoding"], errors=kwargs["errors"]))

    monkeypatch.setattr(job_runner.sys, "platform", "win32")
    monkeypatch.setattr(job_runner.subprocess, "run", fake_run)
    assert job_runner.is_process_alive(4242) is False
    assert seen["encoding"] == "utf-8" and seen["errors"] == "replace" and seen["text"] is True


def test_nvidia_smi_is_decoded_as_utf8(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake_run(command: list[str], **kwargs: Any) -> Any:
        seen.update(kwargs)
        return SimpleNamespace(stdout="20480\n12000\n")

    monkeypatch.setattr(gpu_memory.subprocess, "run", fake_run)
    assert gpu_memory.gpu_free_gb() == pytest.approx(20.0)
    assert seen["encoding"] == "utf-8" and seen["errors"] == "replace"


def test_no_bare_text_subprocess_in_the_review_code() -> None:
    root = Path(__file__).resolve().parents[1] / "samcloud"
    files = list((root / "assistant").rglob("*.py")) + [root / "dxf" / "ai_review.py", root / "dxf" / "job_runner.py",
                                                         root / "core" / "gpu_memory.py"]
    for path in files:
        text = path.read_text(encoding="utf-8")
        for index, line in enumerate(text.splitlines()):
            window = "\n".join(text.splitlines()[max(0, index - 6):index + 4])
            if "text=True" in line and ("capture_output=True" in window or "PIPE" in window):
                assert "encoding=" in window, f"{path.name}:{index + 1} decodes console output with the locale code page"


def test_review_report_json_round_trip_of_the_gpu_fields(tmp_path: Path) -> None:
    report = ai_review.empty_report("ok", "", scope=LEVEL_ID)
    report.update({"gpu": {"released_gb": 18.9}, "ollama_context": {"num_ctx": 65536}, "ollama_unloaded": True})
    assert json.loads(json.dumps(report))["ollama_context"]["num_ctx"] == 65536
