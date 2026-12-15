"""Read sibling repositories without importing CLIP or modifying their files."""
from functools import lru_cache
from pathlib import Path
import importlib
import sys
import types

PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT.parent


def source_module(name, path):
    if name in sys.modules:
        return sys.modules[name]
    module = types.ModuleType(name)
    module.__file__ = str(path)
    module.__package__ = name.rpartition(".")[0]
    sys.modules[name] = module
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        exec(compile(Path(path).read_text(), str(path), "exec"), module.__dict__)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    finally:
        sys.dont_write_bytecode = previous
    return module


@lru_cache(None)
def retha_core():
    return source_module("_tamt_retha_core", WORKSPACE / "ReTHA/retha/retha.py")


@lru_cache(None)
def tamt_dataset():
    # Skip data/__init__.py, whose absolute data.* imports assume TAMT is cwd.
    name = "_tamt_original_data"
    package = types.ModuleType(name)
    package.__path__ = [str(WORKSPACE / "TAMT/data")]
    sys.modules.setdefault(name, package)
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        return importlib.import_module(name + ".dataset")
    finally:
        sys.dont_write_bytecode = previous


@lru_cache(None)
def tamt_methods():
    name = "_tamt_original_methods"
    package = types.ModuleType(name)
    package.__path__ = [str(WORKSPACE / "TAMT/methods")]
    sys.modules.setdefault(name, package)
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        return importlib.import_module(name + ".meta_deepbdc")
    finally:
        sys.dont_write_bytecode = previous
