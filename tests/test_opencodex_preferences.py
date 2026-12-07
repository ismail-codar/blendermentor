# SPDX-License-Identifier: GPL-3.0-or-later
# Tests for the OpenCodex provider in preferences (model fetch, connection test,
# API-key gating) and in the chat panel's error formatting. HTTP is mocked.
#
# Run inside Blender:
#   blender --background --python tests/test_opencodex_preferences.py
# or with plain Python (Blender modules are stubbed):
#   python tests/test_opencodex_preferences.py

import io
import json
import os
import sys
import types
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

import addon.preferences as prefs_mod  # noqa: E402
import addon.ui.chat_panel as chat_panel  # noqa: E402

from test_openai_compat_loop import _Transport  # noqa: E402

HOST = "http://localhost:10100"


def _prefs(**kw):
    p = types.SimpleNamespace(
        provider="OPENCODEX", api_key="", opencodex_api_key="",
        opencodex_host=HOST, ollama_host="http://localhost:11434",
        model_id="anthropic/claude-x",
    )
    p.__dict__.update(kw)
    p.get_selected_model_id = lambda: p.model_id
    p.fetched_models = mock.MagicMock()
    return p


def _context(prefs):
    addon = types.SimpleNamespace(preferences=prefs)
    return types.SimpleNamespace(preferences=types.SimpleNamespace(
        addons={prefs_mod.__package__: addon}))


def _run_operator(op_cls, prefs, transport):
    op = op_cls()
    reports = []
    op.report = lambda level, msg: reports.append((sorted(level)[0], msg))
    with mock.patch("urllib.request.urlopen", transport):
        result = op.execute(_context(prefs))
    return result, reports


class TestFetchModels(unittest.TestCase):

    def test_lists_provider_model_ids_in_order(self):
        transport = _Transport({"data": [{"id": "anthropic/claude-x"}, {"id": "openai/gpt-y"}]})
        with mock.patch("urllib.request.urlopen", transport):
            models = prefs_mod.BLENDERMENTOR_OT_fetch_models._fetch(
                "OPENCODEX", "", opencodex_host=HOST)
        self.assertEqual(models, [("anthropic/claude-x", "anthropic/claude-x"),
                                  ("openai/gpt-y", "openai/gpt-y")])
        self.assertEqual(transport.requests[0]["url"], f"{HOST}/v1/models")
        self.assertNotIn("authorization", transport.requests[0]["headers"])

    def test_empty_list(self):
        transport = _Transport({"data": []})
        with mock.patch("urllib.request.urlopen", transport):
            models = prefs_mod.BLENDERMENTOR_OT_fetch_models._fetch(
                "OPENCODEX", "", opencodex_host=HOST)
        self.assertEqual(models, [])

    def test_key_sent_as_bearer(self):
        transport = _Transport({"data": []})
        with mock.patch("urllib.request.urlopen", transport):
            prefs_mod.BLENDERMENTOR_OT_fetch_models._fetch("OPENCODEX", "abc", opencodex_host=HOST)
        self.assertEqual(transport.requests[0]["headers"]["authorization"], "Bearer abc")

    def test_host_with_v1_is_not_doubled(self):
        transport = _Transport({"data": []})
        with mock.patch("urllib.request.urlopen", transport):
            prefs_mod.BLENDERMENTOR_OT_fetch_models._fetch(
                "OPENCODEX", "", opencodex_host=f"{HOST}/v1/")
        self.assertEqual([r["url"] for r in transport.requests], [f"{HOST}/v1/models"])

    def test_operator_needs_no_key_and_uses_opencodex_key_only(self):
        transport = _Transport({"data": [{"id": "anthropic/claude-x"}]})
        result, _ = _run_operator(prefs_mod.BLENDERMENTOR_OT_fetch_models,
                                  _prefs(api_key="sk-other-provider"), transport)
        self.assertEqual(result, {'FINISHED'})
        self.assertNotIn("authorization", transport.requests[0]["headers"])

    def test_operator_http_error_shows_proxy_message(self):
        err = urllib.error.HTTPError(f"{HOST}/v1/models", 401, "Unauthorized", {},
                                     io.BytesIO(b'{"error": {"message": "invalid key"}}'))
        result, reports = _run_operator(prefs_mod.BLENDERMENTOR_OT_fetch_models,
                                        _prefs(), _Transport(err))
        self.assertEqual(result, {'CANCELLED'})
        self.assertIn("invalid key", reports[-1][1])
        self.assertNotIn("ocx start", reports[-1][1])

    def test_operator_unreachable_suggests_ocx_start(self):
        result, reports = _run_operator(prefs_mod.BLENDERMENTOR_OT_fetch_models, _prefs(),
                                        _Transport(urllib.error.URLError("Connection refused")))
        self.assertEqual(result, {'CANCELLED'})
        self.assertIn("ocx start", reports[-1][1])
        self.assertIn(HOST, reports[-1][1])


class TestConnection(unittest.TestCase):

    def test_success_uses_chat_completions_and_60s_timeout(self):
        transport = _Transport({"choices": [{"message": {"content": "OK"}}]})
        result, reports = _run_operator(prefs_mod.BLENDERMENTOR_OT_test_connection,
                                        _prefs(opencodex_api_key="abc"), transport)
        self.assertEqual(result, {'FINISHED'})
        req = transport.requests[0]
        self.assertEqual(req["url"], f"{HOST}/v1/chat/completions")
        self.assertEqual(req["timeout"], 60)
        self.assertEqual(req["headers"]["authorization"], "Bearer abc")
        self.assertEqual(req["body"]["model"], "anthropic/claude-x")

    def test_unselected_model_sends_nothing(self):
        transport = _Transport()
        result, reports = _run_operator(prefs_mod.BLENDERMENTOR_OT_test_connection,
                                        _prefs(model_id="NONE"), transport)
        self.assertEqual(result, {'CANCELLED'})
        self.assertIn("Fetch Models", reports[-1][1])
        self.assertEqual(transport.requests, [])

    def test_http_error_shows_proxy_message(self):
        err = urllib.error.HTTPError(f"{HOST}/v1/chat/completions", 400, "Bad Request", {},
                                     io.BytesIO(b'{"error": {"message": "unknown model"}}'))
        result, reports = _run_operator(prefs_mod.BLENDERMENTOR_OT_test_connection,
                                        _prefs(), _Transport(err))
        self.assertEqual(result, {'CANCELLED'})
        self.assertIn("unknown model", reports[-1][1])


class TestKeyGateAndErrors(unittest.TestCase):

    def test_key_gate(self):
        self.assertFalse(prefs_mod.provider_requires_api_key("OPENCODEX"))
        self.assertFalse(prefs_mod.provider_requires_api_key("OLLAMA"))
        self.assertTrue(prefs_mod.provider_requires_api_key("DEEPSEEK"))

    def test_provider_enum_lists_opencodex(self):
        prop = prefs_mod.BlenderMentorPreferences.__annotations__["provider"]
        keywords = prop.keywords if hasattr(prop, "keywords") else prop[1]
        self.assertIn("OPENCODEX", [item[0] for item in keywords["items"]])

    def test_ocx_start_message_survives_error_formatting(self):
        err = RuntimeError("Cannot reach OpenCodex at http://localhost:10100. Is it running? "
                           "Start it with `ocx start`. (Connection refused)")
        self.assertIn("ocx start", chat_panel._format_user_friendly_error(err))

    def test_other_connection_errors_still_formatted(self):
        msg = chat_panel._format_user_friendly_error(RuntimeError("Connection refused"))
        self.assertIn("No internet connection", msg)


if __name__ == "__main__":
    result = unittest.main(argv=[sys.argv[0]], exit=False).result
    sys.exit(0 if result.wasSuccessful() else 1)
