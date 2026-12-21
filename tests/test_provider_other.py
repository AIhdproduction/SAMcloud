# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Exercise both compatible protocols over loopback, without a model server."""
import json
import logging
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from samcloud.assistant.providers.base import AuthError, ChatMessage, ToolSpec, get_provider
from samcloud.assistant.settings import AssistantSettings, is_configured


@pytest.fixture
def endpoint():
    requests = []
    replies = {"/props": {}, "/v1/models": {"data": [{"id": "vision", "max_model_len": 65536}]}}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def respond(self, data, status=200):
            body = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            requests.append((path, {}, self.headers))
            self.respond(replies.get(path, {}), 200 if path in replies else 404)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, body, self.headers))
            if self.path == "/v1/chat/completions":
                done = body["messages"][-1]["role"] == "tool"
                msg = {"role": "assistant", "content": "done" if done else None}
                if not done:
                    msg["tool_calls"] = [{"id": "check1", "type": "function",
                                          "function": {"name": "measure", "arguments": "{}"}}]
                self.respond({"choices": [{"message": msg, "finish_reason": "stop" if done else "tool_calls"}]})
            elif self.path == "/v1/messages":
                done = body["messages"][-1]["content"][0]["type"] == "tool_result"
                block = ({"type": "text", "text": "done"} if done else
                         {"type": "tool_use", "id": "check1", "name": "measure", "input": {}})
                self.respond({"content": [block], "stop_reason": "end_turn" if done else "tool_use"})
            else:
                self.respond({}, 404)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", replies, requests
        finally:
            server.shutdown()
            worker.join()


@pytest.mark.parametrize("kind,path", [("openai", "/v1/chat/completions"), ("anthropic", "/v1/messages")])
def test_tool_round_and_connection(endpoint, kind, path):
    url, replies, requests = endpoint
    settings = AssistantSettings(provider="other", other_base_url=url + "/v1", other_api_kind=kind,
                                 other_model="vision")
    assert is_configured(settings, {})
    adapter = get_provider("other", settings, {})
    assert adapter.test_connection(None).ok
    assert adapter.model_info("vision").context_length == 65536
    tools = [ToolSpec("measure", "Measure the selected object.", {"type": "object"})]
    messages = [ChatMessage("user", "Measure this object.")]
    options = dict(model=settings.other_model, max_tokens=1024, timeout=3, effort="high")
    first = adapter.chat(messages, tools, **options)
    call, = first.message.tool_calls
    assert (call.name, call.arguments) == ("measure", {})
    messages.extend([first.message, ChatMessage("tool", "2 m", tool_call_id=call.id)])
    final = adapter.chat(messages, tools, **options)
    assert final.message.content == "done"
    assert [item[0] for item in requests][-2:] == [path, path]
    assert all(not headers.get("Authorization") and not headers.get("x-api-key") for _, _, headers in requests)


@pytest.mark.parametrize("props,row,expected", [
    ({"default_generation_settings": {"n_ctx": 16384}}, {"context_length": 99999}, 16384),
    ({"n_ctx": 24000}, {}, 24000),
    ({}, {"context_length": 100000}, 100000),
    ({}, {"meta": {"n_ctx_train": 45056}}, 45056),
    ({}, {}, 32768),
])
def test_serving_context_precedes_the_selected_model(endpoint, props, row, expected, caplog):
    url, replies, requests = endpoint
    replies["/props"] = props
    replies["/v1/models"] = {"data": [{"id": "different", "context_length": 9999}, {"id": "vision", **row}]}
    caplog.set_level(logging.INFO)
    provider = get_provider("other", AssistantSettings(other_base_url=url), {})
    assert provider.model_info("vision").context_length == expected
    assert requests[0][0] == "/props"
    assert ("using 32768 tokens" in caplog.text) == (expected == 32768)
    configured = get_provider("other", AssistantSettings(other_base_url=url, other_context_window=20000), {})
    assert configured.model_info("vision").context_length == 20000


def test_remote_key_and_url_validation():
    settings = AssistantSettings(provider="other", other_base_url="https://endpoint.invalid")
    assert not is_configured(settings, {})
    with pytest.raises(AuthError, match="remote endpoint requires an API key"):
        get_provider("other", settings, {})
    assert is_configured(settings, {"other_api_key": "dummy"})
    settings.other_base_url = "https://user:secret@endpoint.invalid"
    with pytest.raises(ValueError, match="without credentials"):
        get_provider("other", settings, {})


def test_prepare_gpu_only_for_local_endpoint(monkeypatch):
    from samcloud.dxf.ai_review import prepare_gpu

    monkeypatch.setattr("samcloud.core.gpu_memory.release_cuda_memory", lambda: {"released": True})
    monkeypatch.setattr("samcloud.core.gpu_memory.describe_release", lambda result: "released")
    settings = AssistantSettings(provider="other", other_base_url="https://endpoint.invalid")
    assert prepare_gpu(settings) is None
    settings.other_base_url = "http://127.0.0.1"
    assert prepare_gpu(settings) == {"released": True}
