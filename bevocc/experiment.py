"""Reproducibility helpers for training and evaluation experiments."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def git_state(project_root: Path) -> dict:
    try:
        head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=project_root, text=True
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=project_root, text=True
        ).splitlines()
        diff = subprocess.check_output(["git", "diff", "--binary"], cwd=project_root)
    except (OSError, subprocess.CalledProcessError):
        return {"git_head": None, "working_tree_status": ["unavailable"], "diff_sha256": None}
    return {
        "git_head": head,
        "working_tree_status": status,
        "diff_sha256": hashlib.sha256(diff).hexdigest(),
    }


def write_reproducibility_bundle(
    output_dir: str | Path,
    *,
    config: dict,
    seed: int,
    train_tokens: list[str],
    val_tokens: list[str],
    command: list[str] | None = None,
) -> dict:
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    project_root = Path(__file__).resolve().parents[1]
    now = datetime.now(timezone.utc).isoformat()
    current_command = command or [sys.executable, *sys.argv]
    cuda_properties = None
    if torch.cuda.is_available():
        properties = torch.cuda.get_device_properties(torch.cuda.current_device())
        cuda_properties = {
            "name": properties.name,
            "total_memory_bytes": properties.total_memory,
            "compute_capability": [properties.major, properties.minor],
            "torch_cuda_runtime": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
        }
    manifest = {
        "created_at_utc": now,
        "command": current_command,
        "invocations": [{"at_utc": now, "command": current_command}],
        "seed": seed,
        "repository": git_state(project_root),
        "software": {
            "python": sys.version,
            "torch": torch.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "hardware": {
            "cpu_count": os.cpu_count(),
            "torch_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads(),
            "cuda_available": torch.cuda.is_available(),
            "cuda_device": (
                torch.cuda.get_device_name(torch.cuda.current_device())
                if torch.cuda.is_available() else None
            ),
            "cuda_properties": cuda_properties,
        },
        "dataset": {
            "version": config["data"]["version"],
            "dataroot": str(Path(config["data"]["dataroot"]).resolve()),
            "gt_dir": str(Path(config["data"]["gt_dir"]).resolve()),
            "gt_schema_version": "bevocc-observed-occupancy-v1",
            "train_split": config["data"]["train_split"],
            "val_split": config["data"]["val_split"],
            "train_tokens": train_tokens,
            "val_tokens": val_tokens,
        },
    }
    manifest_path = output_dir / "reproducibility.json"
    if manifest_path.is_file():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        previous_invocations = previous.get("invocations") or [{
            "at_utc": previous.get("created_at_utc"),
            "command": previous.get("command"),
        }]
        manifest["created_at_utc"] = previous.get("created_at_utc", now)
        manifest["command"] = previous.get("command", current_command)
        manifest["invocations"] = [
            *previous_invocations, {"at_utc": now, "command": current_command}
        ]
    (output_dir / "config_snapshot.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    try:
        freeze = subprocess.check_output(
            [sys.executable, "-m", "pip", "freeze"], text=True
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        freeze = f"unavailable: {exc}\n"
    (output_dir / "pip_freeze.txt").write_text(freeze, encoding="utf-8")
    return manifest


def deterministic_subset_indices(length: int, limit: int | None, seed: int) -> list[int]:
    if limit is None or limit >= length:
        return list(range(length))
    if limit <= 0:
        raise ValueError("Subset limits must be positive.")
    return sorted(random.Random(seed).sample(range(length), limit))


def capture_rng_state(data_generator: torch.Generator | None = None) -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if data_generator is not None:
        state["data_generator"] = data_generator.get_state()
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict, data_generator: torch.Generator | None = None) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if data_generator is not None and "data_generator" in state:
        data_generator.set_state(state["data_generator"])
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])
