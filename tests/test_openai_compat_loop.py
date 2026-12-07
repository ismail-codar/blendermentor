# SPDX-License-Identifier: GPL-3.0-or-later
# Tests for the shared OpenAI-compatible tool loop used by the DeepSeek and
# OpenCodex providers. The HTTP transport is mocked, so no network is needed.
#
# Run inside Blender:
#   blender --background --python tests/test_openai_compat_loop.py
# or with plain Python (Blender modules are stubbed):
#   python tests/test_openai_compat_loop.py

import io
import json
import os
import sys
import threading
import unittest
import urllib.error
from unittest import mock

tests_dir = os.path.dirname(os.path.abspath(__file__))
addon_dir = os.path.dirname(tests_dir)
for p in (addon_dir, tests_dir):
    if p not in sys.path:
        sys.path.insert(0, p)

import _bpy_stub  # noqa: E402
_bpy_stub.install()

import addon.ai_client as ai_client  # noqa: E402


class _FakeResponse:
    def __init__(self, payload):
        self._body = json.dumps(payload).encode("utf-8")

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _Transport:
    """Records every request and replays queued responses or exceptions."""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.requests = []

    def __call__(self, req, timeout=None, context=None):
        self.requests.append({
            "url": req.full_url,
            "headers": {k.lower(): v for k, v in req.header_items()},
            "body": json.loads(req.data.decode("utf-8")) if req.data else None,
            "timeout": timeout,
        })
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return _FakeResponse(outcome)


def _final(content):
    return {"choices": [{"message": {"role": "assistant", "content": content}}]}


def _tool_call(call_id, name, args):
    return {"choices": [{"message": {
        "role": "assistant",
        "content": None,
        "tool_calls": [{
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)},
        }],
    }}]}


class _Prefs:
    def __init__(self, **kw):
        self.provider = kw.get("provider", "DEEPSEEK")
        self.api_key = kw.get("api_key", "")
        self.opencodex_api_key = kw.get("opencodex_api_key", "")
        self.opencodex_host = kw.get("opencodex_host", "http://localhost:10100")
        self.model_id = kw.get("model_id", "deepseek-chat")
        self.allow_python_eval = False
        self.enable_web_search = True
        self.developer_mode = False

    def get_selected_model_id(self):
        return self.model_id


def _noop_status(_msg):
    pass


class TestDeepSeekWrapper(unittest.TestCase):
    """Characterizes DeepSeek behavior that must survive the shared-loop extraction."""

    def test_final_content_returned_unchanged(self):
        transport = _Transport(_final('{"steps": []}'))
        with mock.patch("urllib.request.urlopen", transport):
            out = ai_client._deepseek_tool_loop(_Prefs(api_key="sk-1"), "{}", "q", _noop_status)
        self.assertEqual(out, '{"steps": []}')
        req = transport.requests[0]
        self.assertEqual(req["url"], "https://api.deepseek.com/chat/completions")
        self.assertEqual(req["headers"]["authorization"], "Bearer sk-1")
        self.assertEqual(req["timeout"], 60)
        self.assertEqual(req["body"]["model"], "deepseek-chat")
        self.assertIn("tools", req["body"])

    def test_tool_round_trip_carries_tool_call_id(self):
        transport = _Transport(
            _tool_call("call_1", "get_selection_info", {}),
            _final("done"),
        )
        with mock.patch("urllib.request.urlopen", transport), \
                mock.patch.object(ai_client, "execute_tool", return_value={"ok": True}) as exe:
            out = ai_client._deepseek_tool_loop(_Prefs(api_key="k"), "{}", "q", _noop_status)
        self.assertEqual(out, "done")
        exe.assert_called_once()
        self.assertEqual(exe.call_args[0][0], "get_selection_info")
        second = transport.requests[1]["body"]["messages"]
        self.assertEqual(second[-2]["role"], "assistant")
        self.assertEqual(second[-1], {"role": "tool", "content": json.dumps({"ok": True}),
                                      "tool_call_id": "call_1"})

    def test_reasoner_model_sends_no_tools(self):
        transport = _Transport(_final("x"))
        with mock.patch("urllib.request.urlopen", transport):
            ai_client._deepseek_tool_loop(_Prefs(api_key="k", model_id="deepseek-reasoner"),
                                          "{}", "q", _noop_status)
        self.assertNotIn("tools", transport.requests[0]["body"])

    def test_cancel_before_request(self):
        ev = threading.Event()
        ev.set()
        transport = _Transport()
        with mock.patch("urllib.request.urlopen", transport):
            with self.assertRaises(InterruptedError):
                ai_client._deepseek_tool_loop(_Prefs(api_key="k"), "{}", "q", _noop_status,
                                              cancel_event=ev)
        self.assertEqual(transport.requests, [])

    def test_http_error_message_names_deepseek(self):
        err = urllib.error.HTTPError(
            "https://api.deepseek.com/chat/completions", 401, "Unauthorized", {},
            io.BytesIO(b'{"error": {"message": "bad key"}}'))
        transport = _Transport(err)
        with mock.patch("urllib.request.urlopen", transport):
            with self.assertRaises(RuntimeError) as cm:
                ai_client._deepseek_tool_loop(_Prefs(api_key="k"), "{}", "q", _noop_status)
        self.assertTrue(str(cm.exception).startswith("DeepSeek API Error (401)"))
        self.assertIn("bad key", str(cm.exception))

    def test_url_error_propagates_unchanged(self):
        transport = _Transport(urllib.error.URLError("Connection refused"))
        with mock.patch("urllib.request.urlopen", transport):
            with self.assertRaises(urllib.error.URLError) as cm:
                ai_client._deepseek_tool_loop(_Prefs(api_key="k"), "{}", "q", _noop_status)
        self.assertNotIn("ocx start", str(cm.exception))


class TestOpenCodexPath(unittest.TestCase):

    def _run(self, transport, **prefs_kw):
        prefs_kw.setdefault("provider", "OPENCODEX")
        prefs_kw.setdefault("model_id", "anthropic/claude-sonnet-4-5")
        with mock.patch("urllib.request.urlopen", transport):
            return ai_client._opencodex_tool_loop(_Prefs(**prefs_kw), "{}", "q", _noop_status)

    def test_host_normalization(self):
        for raw in ("http://localhost:10100", "http://localhost:10100/",
                    "http://localhost:10100/v1", " http://localhost:10100/v1/ "):
            self.assertEqual(ai_client.normalize_opencodex_host(raw), "http://localhost:10100", raw)
        self.assertEqual(ai_client.normalize_opencodex_host(""), "http://localhost:10100")

    def test_request_shape_without_key(self):
        transport = _Transport(_final("ok"))
        out = self._run(transport, opencodex_host="http://localhost:10100/v1")
        self.assertEqual(out, "ok")
        req = transport.requests[0]
        self.assertEqual(req["url"], "http://localhost:10100/v1/chat/completions")
        self.assertNotIn("authorization", req["headers"])
        self.assertEqual(req["body"]["model"], "anthropic/claude-sonnet-4-5")
        self.assertEqual(req["timeout"], 120)
        self.assertIn("tools", req["body"])

    def test_key_sent_as_bearer(self):
        transport = _Transport(_final("ok"))
        self._run(transport, opencodex_api_key="abc")
        self.assertEqual(transport.requests[0]["headers"]["authorization"], "Bearer abc")

    def test_shared_api_key_is_never_sent(self):
        transport = _Transport(_final("ok"))
        self._run(transport, api_key="sk-deepseek-secret", opencodex_api_key="")
        self.assertNotIn("authorization", transport.requests[0]["headers"])

    def test_unselected_model_blocks_request(self):
        for model in ("", "NONE", "deepseek-chat"):
            transport = _Transport()
            with self.assertRaises(RuntimeError) as cm:
                self._run(transport, model_id=model)
            self.assertIn("Fetch Models", str(cm.exception), model)
            self.assertEqual(transport.requests, [], model)

    def test_unreachable_host_suggests_ocx_start(self):
        transport = _Transport(urllib.error.URLError("Connection refused"))
        with self.assertRaises(RuntimeError) as cm:
            self._run(transport, opencodex_host="http://127.0.0.1:10100")
        msg = str(cm.exception)
        self.assertIn("http://127.0.0.1:10100", msg)
        self.assertIn("ocx start", msg)

    def test_http_error_is_not_reported_as_unreachable(self):
        err = urllib.error.HTTPError(
            "http://localhost:10100/v1/chat/completions", 400, "Bad Request", {},
            io.BytesIO(b'{"error": {"message": "unknown model"}}'))
        with self.assertRaises(RuntimeError) as cm:
            self._run(_Transport(err))
        self.assertIn("unknown model", str(cm.exception))
        self.assertNotIn("ocx start", str(cm.exception))

    def test_ask_ai_routes_opencodex(self):
        transport = _Transport(_final('{"summary": "s", "steps": [{"index": 1, "instruction": "Do it"}]}'))
        with mock.patch("urllib.request.urlopen", transport):
            result = ai_client.ask_ai(
                _Prefs(provider="OPENCODEX", model_id="openai/gpt-5"), "{}", "q")
        self.assertEqual(result["steps"][0]["instruction"], "Do it")
        self.assertEqual(transport.requests[0]["url"], "http://localhost:10100/v1/chat/completions")


if __name__ == "__main__":
    result = unittest.main(argv=[sys.argv[0]], exit=False).result
    sys.exit(0 if result.wasSuccessful() else 1)
