# SPDX-License-Identifier: GPL-3.0-or-later
# Minimal stand-ins for Blender modules so pure-logic tests can also run with a
# plain Python interpreter. Inside Blender the real modules are used untouched.

import sys
import types
from unittest import mock


def _make_module(name):
    mod = types.ModuleType(name)
    fallback = mock.MagicMock(name=name)

    def __getattr__(attr):
        return getattr(fallback, attr)

    mod.__getattr__ = __getattr__
    return mod


def install():
    """Install stub bpy/bmesh/mathutils modules when not running inside Blender."""
    try:
        import bpy  # noqa: F401
        return False
    except ImportError:
        pass

    bpy = _make_module("bpy")

    types_mod = _make_module("bpy.types")
    for cls_name in ("Operator", "AddonPreferences", "PropertyGroup", "Panel",
                     "Menu", "UIList", "Header", "SpaceView3D"):
        setattr(types_mod, cls_name, type(cls_name, (), {}))
    bpy.types = types_mod

    props_mod = _make_module("bpy.props")

    def _prop(kind):
        def factory(**kwargs):
            return (kind, kwargs)
        return factory

    for prop_name in ("StringProperty", "EnumProperty", "BoolProperty",
                      "IntProperty", "FloatProperty", "CollectionProperty",
                      "PointerProperty", "FloatVectorProperty"):
        setattr(props_mod, prop_name, _prop(prop_name))
    bpy.props = props_mod

    bpy.__path__ = []  # mark as a package so "from bpy.x import y" resolves
    app_mod = _make_module("bpy.app")
    app_mod.online_access = True
    handlers_mod = _make_module("bpy.app.handlers")
    handlers_mod.persistent = lambda fn: fn
    app_mod.handlers = handlers_mod
    bpy.app = app_mod

    sys.modules["bpy"] = bpy
    sys.modules["bpy.app"] = app_mod
    sys.modules["bpy.app.handlers"] = handlers_mod
    sys.modules["bpy.types"] = types_mod
    sys.modules["bpy.props"] = props_mod
    for name in ("bmesh", "mathutils", "gpu", "gpu_extras", "bpy_extras", "blf", "bgl"):
        stub = _make_module(name)
        stub.__path__ = []
        sys.modules.setdefault(name, stub)
    sys.meta_path.insert(0, _StubSubmoduleFinder())
    return True


_STUB_ROOTS = ("bpy", "bmesh", "mathutils", "gpu", "gpu_extras", "bpy_extras", "blf", "bgl")


class _StubSubmoduleFinder:
    """Creates a stub module for any submodule of a stubbed Blender package."""

    def find_spec(self, fullname, path=None, target=None):
        import importlib.util
        if "." in fullname and fullname.split(".", 1)[0] in _STUB_ROOTS:
            return importlib.util.spec_from_loader(fullname, self)
        return None

    def create_module(self, spec):
        mod = _make_module(spec.name)
        mod.__path__ = []
        return mod

    def exec_module(self, module):
        parent_name, _, child = module.__name__.rpartition(".")
        setattr(sys.modules[parent_name], child, module)
