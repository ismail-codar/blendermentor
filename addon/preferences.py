# SPDX-License-Identifier: GPL-3.0-or-later
# BlenderMentor — Addon Preferences (API keys, provider, model fetching, dev mode)

import bpy
import urllib.request
import urllib.error
import json
import ssl

from .ai_client import (
    OPENCODEX_DEFAULT_HOST,
    OPENCODEX_NO_MODEL_MSG,
    normalize_opencodex_host,
    opencodex_headers,
    opencodex_model_is_selected,
    opencodex_unreachable_msg,
)


# Providers that run locally and work without an API key.
_KEYLESS_PROVIDERS = {'OLLAMA', 'OPENCODEX'}


def provider_requires_api_key(provider: str) -> bool:
    return provider not in _KEYLESS_PROVIDERS


def _provider_key(prefs) -> str:
    """The key a provider should send: OpenCodex has its own field so a
    leftover key for another provider never reaches the proxy host."""
    if prefs.provider == 'OPENCODEX':
        return getattr(prefs, "opencodex_api_key", "")
    return prefs.api_key


def _http_error_message(e) -> str:
    """Prefer the server's JSON error.message over the bare HTTP reason."""
    try:
        body = e.read().decode("utf-8")
        msg = json.loads(body).get("error", {}).get("message") or body
    except Exception:
        msg = e.reason
    return f"HTTP {e.code}: {msg}"


# ---------------------------------------------------------------------------
# Dynamic model list stored per-session (not saved to .blend)
# ---------------------------------------------------------------------------

class ModelItem(bpy.types.PropertyGroup):
    """A single model entry fetched from the provider API."""
    name: bpy.props.StringProperty(name="Name")
    model_id: bpy.props.StringProperty(name="Model ID")


# ---------------------------------------------------------------------------
# Operators — Fetch Models / Test Connection
# ---------------------------------------------------------------------------

class BLENDERMENTOR_OT_fetch_models(bpy.types.Operator):
    bl_idname = "blendermentor.fetch_models"
    bl_label = "Fetch Models"
    bl_description = "Fetch available models from the selected AI provider"

    def execute(self, context):
        import bpy
        if hasattr(bpy.app, "online_access") and not bpy.app.online_access:
            self.report({'ERROR'}, "Internet access is disabled in Blender's System Preferences (Allow Internet Access).")
            return {'CANCELLED'}

        prefs = context.preferences.addons[__package__].preferences
        api_key = _provider_key(prefs)

        if provider_requires_api_key(prefs.provider) and not api_key:
            self.report({'ERROR'}, "Please enter an API key first.")
            return {'CANCELLED'}

        try:
            models = self._fetch(prefs.provider, api_key, prefs.ollama_host,
                                 opencodex_host=getattr(prefs, "opencodex_host", ""))
        except urllib.error.HTTPError as e:
            self.report({'ERROR'}, f"Failed to fetch models: {_http_error_message(e)}")
            return {'CANCELLED'}
        except urllib.error.URLError as e:
            if prefs.provider == 'OPENCODEX':
                self.report({'ERROR'}, opencodex_unreachable_msg(
                    normalize_opencodex_host(prefs.opencodex_host), e.reason))
            elif prefs.provider == 'OLLAMA':
                self.report({'ERROR'},
                            f"Cannot reach Ollama at {prefs.ollama_host}. "
                            f"Is Ollama running? ({e.reason})")
            else:
                self.report({'ERROR'}, f"Failed to fetch models: {e}")
            return {'CANCELLED'}
        except Exception as e:
            self.report({'ERROR'}, f"Failed to fetch models: {e}")
            return {'CANCELLED'}

        prefs.fetched_models.clear()
        for model_id, display in models:
            item = prefs.fetched_models.add()
            item.name = display
            item.model_id = model_id

        if models:
            prefs.selected_model_index = 0
            self.report({'INFO'}, f"Fetched {len(models)} models.")
        else:
            self.report({'WARNING'}, "No models found.")

        return {'FINISHED'}

    # -- provider-specific fetch logic --
    @staticmethod
    def _fetch(provider, api_key, ollama_host="", opencodex_host=""):
        """Return list of (model_id, display_name) tuples."""
        ctx = ssl.create_default_context()

        if provider == 'OPENCODEX':
            host = normalize_opencodex_host(opencodex_host)
            headers = {"Accept": "application/json"}
            headers.update(opencodex_headers(api_key))
            req = urllib.request.Request(f"{host}/v1/models", headers=headers)
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode())
            return [(m["id"], m["id"]) for m in data.get("data", []) if m.get("id")]

        if provider == 'GEMINI':
            url = (
                "https://generativelanguage.googleapis.com/v1beta/models"
                f"?key={api_key}"
            )
            req = urllib.request.Request(url)
            with urllib.request.urlopen(req, timeout=15, context=ctx) as resp:
                data = json.loads(resp.read().decode())
            results = []
            for m in data.get("models", []):
                mid = m.get("name", "").replace("models/", "")
                if "generateContent" in str(m.get("supportedGenerationMethods", [])):
                    results.append((mid, m.get("displayName", mid)))
            return results

        elif provider == 'CLAUDE':
            url = "https://api.anthropic.com/v1/models"
            req = urllib.request.Request(url, headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
            })
            with urllib.request.urlopen(req, timeout=15, context=ctx) as resp:
                data = json.loads(resp.read().decode())
            results = []
            for m in data.get("data", []):
                mid = m.get("id", "")
                results.append((mid, m.get("display_name", mid)))
            return results

        elif provider == 'DEEPSEEK':
            url = "https://api.deepseek.com/models"
            req = urllib.request.Request(url, headers={
                "Authorization": f"Bearer {api_key}",
                "Accept": "application/json",
            })
            with urllib.request.urlopen(req, timeout=15, context=ctx) as resp:
                data = json.loads(resp.read().decode())
            results = []
            for m in data.get("data", []):
                mid = m.get("id", "")
                results.append((mid, m.get("name", mid)))
            if not results:
                results = [("deepseek-chat", "deepseek-chat"), ("deepseek-reasoner", "deepseek-reasoner")]
            return results

        elif provider == 'OLLAMA':
            host = (ollama_host or "http://localhost:11434").rstrip("/")
            url = f"{host}/api/tags"
            req = urllib.request.Request(url)
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode())
            results = []
            for m in data.get("models", []):
                name = m.get("name", "")
                # Display: "llama3:8b (4.7 GB)" when size info is available
                size_gb = m.get("size", 0) / (1024 ** 3)
                display = f"{name} ({size_gb:.1f} GB)" if size_gb > 0 else name
                results.append((name, display))
            return results

        return []


class BLENDERMENTOR_OT_test_connection(bpy.types.Operator):
    bl_idname = "blendermentor.test_connection"
    bl_label = "Test Connection"
    bl_description = "Send a minimal request to verify the API key works"

    def execute(self, context):
        import bpy
        if hasattr(bpy.app, "online_access") and not bpy.app.online_access:
            self.report({'ERROR'}, "Internet access is disabled in Blender's System Preferences (Allow Internet Access).")
            return {'CANCELLED'}

        prefs = context.preferences.addons[__package__].preferences
        api_key = _provider_key(prefs)

        if provider_requires_api_key(prefs.provider) and not api_key:
            self.report({'ERROR'}, "Please enter an API key first.")
            return {'CANCELLED'}

        model_id = prefs.get_selected_model_id()

        if prefs.provider == 'OPENCODEX':
            return self._test_opencodex(prefs, api_key, model_id)

        try:
            ctx = ssl.create_default_context()

            if prefs.provider == 'GEMINI':
                url = (
                    f"https://generativelanguage.googleapis.com/v1beta/"
                    f"models/{model_id}:generateContent?key={api_key}"
                )
                body = json.dumps({
                    "contents": [{"parts": [{"text": "Say OK"}]}]
                }).encode()
                req = urllib.request.Request(
                    url, data=body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=15, context=ctx) as resp:
                    resp.read()
                self.report({'INFO'}, "✓ Gemini connection successful!")

            elif prefs.provider == 'CLAUDE':
                url = "https://api.anthropic.com/v1/messages"
                body = json.dumps({
                    "model": model_id,
                    "max_tokens": 10,
                    "messages": [{"role": "user", "content": "Say OK"}],
                }).encode()
                req = urllib.request.Request(url, data=body, headers={
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                }, method="POST")
                with urllib.request.urlopen(req, timeout=15, context=ctx) as resp:
                    resp.read()
                self.report({'INFO'}, "✓ Claude connection successful!")

            elif prefs.provider == 'DEEPSEEK':
                url = "https://api.deepseek.com/chat/completions"
                body = json.dumps({
                    "model": model_id or "deepseek-chat",
                    "max_tokens": 10,
                    "messages": [{"role": "user", "content": "Say OK"}],
                }).encode()
                req = urllib.request.Request(
                    url, data=body,
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=15, context=ctx) as resp:
                    resp.read()
                self.report({'INFO'}, "✓ DeepSeek connection successful!")

            elif prefs.provider == 'OLLAMA':
                host = (prefs.ollama_host or "http://localhost:11434").rstrip("/")
                url = f"{host}/api/chat"
                body = json.dumps({
                    "model": model_id,
                    "messages": [{"role": "user", "content": "Say OK"}],
                    "stream": False,
                }).encode()
                req = urllib.request.Request(
                    url, data=body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=30) as resp:
                    resp.read()
                self.report({'INFO'}, f"✓ Ollama connection successful ({model_id})!")

        except urllib.error.URLError as e:
            if prefs.provider == 'OLLAMA':
                self.report({'ERROR'},
                            f"Cannot reach Ollama at {prefs.ollama_host}. "
                            f"Is Ollama running?")
            else:
                self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        except urllib.error.HTTPError as e:
            self.report({'ERROR'}, f"HTTP {e.code}: {e.reason}")
            return {'CANCELLED'}
        except Exception as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}

        return {'FINISHED'}

    def _test_opencodex(self, prefs, api_key, model_id):
        if not opencodex_model_is_selected(model_id):
            self.report({'ERROR'}, OPENCODEX_NO_MODEL_MSG)
            return {'CANCELLED'}

        host = normalize_opencodex_host(prefs.opencodex_host)
        headers = {"Content-Type": "application/json"}
        headers.update(opencodex_headers(api_key))
        body = json.dumps({
            "model": model_id,
            "max_tokens": 10,
            "messages": [{"role": "user", "content": "Say OK"}],
        }).encode()
        req = urllib.request.Request(f"{host}/v1/chat/completions", data=body,
                                     headers=headers, method="POST")
        try:
            # Subscription-routed models can be slow to answer the first request.
            with urllib.request.urlopen(req, timeout=60) as resp:
                resp.read()
        # HTTPError subclasses URLError, so it must be caught first.
        except urllib.error.HTTPError as e:
            self.report({'ERROR'}, _http_error_message(e))
            return {'CANCELLED'}
        except urllib.error.URLError as e:
            self.report({'ERROR'}, opencodex_unreachable_msg(host, e.reason))
            return {'CANCELLED'}
        except Exception as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}

        self.report({'INFO'}, f"✓ OpenCodex connection successful ({model_id})!")
        return {'FINISHED'}


class BLENDERMENTOR_OT_open_api_link(bpy.types.Operator):
    bl_idname = "blendermentor.open_api_link"
    bl_label = "Get API Key"
    bl_description = "Open the API key page in your browser"

    def execute(self, context):
        import webbrowser
        prefs = context.preferences.addons[__package__].preferences
        if prefs.provider == 'GEMINI':
            webbrowser.open("https://aistudio.google.com")
        elif prefs.provider == 'CLAUDE':
            webbrowser.open("https://console.anthropic.com")
        elif prefs.provider == 'DEEPSEEK':
            webbrowser.open("https://platform.deepseek.com/api_keys")
        elif prefs.provider == 'OPENCODEX':
            webbrowser.open("https://opencodex.me/")
        else:  # OLLAMA
            webbrowser.open("https://ollama.com")
        return {'FINISHED'}


# ---------------------------------------------------------------------------
# Callback for dynamic EnumProperty (model selector)
# ---------------------------------------------------------------------------

def _model_enum_items(self, context):
    """Generate enum items from the fetched_models collection."""
    items = []
    for i, m in enumerate(self.fetched_models):
        items.append((m.model_id, m.name, "", i))
    if not items:
        items.append(("NONE", "(click Fetch Models)", "", 0))
    return items


# ---------------------------------------------------------------------------
# AddonPreferences
# ---------------------------------------------------------------------------

class BlenderMentorPreferences(bpy.types.AddonPreferences):
    bl_idname = __package__  # "addon"

    provider: bpy.props.EnumProperty(
        name="AI Provider",
        items=[
            ('GEMINI', "Gemini", "Google Gemini API"),
            ('CLAUDE', "Claude", "Anthropic Claude API"),
            ('DEEPSEEK', "DeepSeek", "DeepSeek API (V3 / R1)"),
            ('OLLAMA', "Ollama (Local)", "Local AI via Ollama — no API key needed"),
            ('OPENCODEX', "OpenCodex (Local Proxy)",
             "Use a Claude or ChatGPT/Codex subscription through a local opencodex proxy"),
        ],
        default='GEMINI',
    )

    api_key: bpy.props.StringProperty(
        name="API Key",
        description="Your API key (stored locally, never in .blend files)",
        subtype='PASSWORD',
        default="",
    )

    ollama_host: bpy.props.StringProperty(
        name="Ollama Host",
        description="URL of your local Ollama server",
        default="http://localhost:11434",
    )

    opencodex_host: bpy.props.StringProperty(
        name="OpenCodex Host",
        description="URL of your opencodex proxy (start it with `ocx start`). "
                    "Use https if it runs on another machine",
        default=OPENCODEX_DEFAULT_HOST,
    )

    opencodex_api_key: bpy.props.StringProperty(
        name="OpenCodex Key",
        description="Optional. Only needed when opencodex is not on localhost",
        subtype='PASSWORD',
        default="",
    )

    fetched_models: bpy.props.CollectionProperty(type=ModelItem)
    selected_model_index: bpy.props.IntProperty(default=0)

    selected_model: bpy.props.EnumProperty(
        name="Model",
        items=_model_enum_items,
    )

    developer_mode: bpy.props.BoolProperty(
        name="Developer Mode",
        description="Enable dev tools in the chat panel",
        default=False,
    )

    allow_python_eval: bpy.props.BoolProperty(
        name="Enable AI Python Evaluation",
        description="Allows the AI to execute arbitrary Python expressions to inspect the scene. Extremely powerful, but use with caution",
        default=True,
    )

    enable_web_search: bpy.props.BoolProperty(
        name="Enable Web Search",
        description="Allow the AI to search the web, Blender docs, and community Q&A for up-to-date information. Disable for privacy or to reduce API costs",
        default=True,
    )

    auto_open_browser: bpy.props.BoolProperty(
        name="Auto-open Console",
        description="Automatically open the BlenderMentor Console in your web browser when Blender starts",
        default=False,
    )

    def get_selected_model_id(self) -> str:
        """Return the model id string from the enum or a sensible default."""
        try:
            return self.selected_model
        except Exception:
            if self.provider == 'GEMINI':
                return "gemini-2.0-flash"
            elif self.provider == 'DEEPSEEK':
                return "deepseek-chat"
            elif self.provider == 'OLLAMA':
                return "llama3"
            return "claude-sonnet-4-20250514"

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True

        # Provider
        layout.prop(self, "provider")

        if self.provider == 'OLLAMA':
            # Ollama: show host URL instead of API key
            layout.prop(self, "ollama_host")
            row = layout.row(align=True)
            row.operator("blendermentor.open_api_link",
                         text="Ollama Website", icon='URL')
        elif self.provider == 'OPENCODEX':
            # OpenCodex: local proxy host plus its own optional key
            layout.prop(self, "opencodex_host")
            row = layout.row(align=True)
            row.prop(self, "opencodex_api_key", text="Key (optional)")
            row.operator("blendermentor.open_api_link", text="", icon='URL')
        else:
            # Cloud providers: show API key
            row = layout.row(align=True)
            row.prop(self, "api_key")
            row.operator("blendermentor.open_api_link", text="", icon='URL')

        # Model selector + fetch
        row = layout.row(align=True)
        row.prop(self, "selected_model", text="Model")
        row.operator("blendermentor.fetch_models", text="", icon='FILE_REFRESH')

        # Test
        layout.operator("blendermentor.test_connection", icon='CHECKMARK')

        layout.separator()
        box = layout.box()
        box.label(text="Advanced Settings", icon='PREFERENCES')
        box.prop(self, "developer_mode")
        box.prop(self, "allow_python_eval")
        box.prop(self, "enable_web_search")
        box.prop(self, "auto_open_browser")


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

_classes = (
    ModelItem,
    BLENDERMENTOR_OT_fetch_models,
    BLENDERMENTOR_OT_test_connection,
    BLENDERMENTOR_OT_open_api_link,
    BlenderMentorPreferences,
)


def register():
    for cls in _classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(_classes):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass
