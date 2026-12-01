"""nuScenes mini smoke-training configuration.

This uses the same camera model as the main configuration but maps train/val
to the official mini splits in :class:`NuScenesBEVDataset`.
"""

from copy import deepcopy
import importlib.util
from pathlib import Path

_base_path = Path(__file__).with_name("bevocc_efficientb4.py")
_spec = importlib.util.spec_from_file_location("bevocc_base_config", _base_path)
if _spec is None or _spec.loader is None:
    raise RuntimeError(f"Unable to load base configuration: {_base_path}")
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
_base_config = _module.config

config = deepcopy(_base_config)
config["data"]["version"] = "v1.0-mini"
config["training"]["epochs"] = 1
config["training"]["batch_size"] = 1
config["training"]["num_workers"] = 0
config["training"]["accumulation_steps"] = 1
config["training"]["checkpoint_dir"] = "checkpoints/mini"
