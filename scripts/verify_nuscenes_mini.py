#!/usr/bin/env python3
"""Verify a complete nuScenes v1.0-mini checkout before Phase 3 execution."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataroot", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    from nuscenes.nuscenes import NuScenes

    root = Path(args.dataroot).expanduser().resolve()
    nusc = NuScenes(version="v1.0-mini", dataroot=str(root), verbose=False)
    missing = []
    required_channels = {
        "LIDAR_TOP", "CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT",
        "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT",
    }
    for sample in nusc.sample:
        absent = required_channels.difference(sample["data"])
        if absent:
            missing.append({"sample": sample["token"], "missing_channels": sorted(absent)})
            continue
        for channel in required_channels:
            sample_data = nusc.get("sample_data", sample["data"][channel])
            path = root / sample_data["filename"]
            if not path.is_file():
                missing.append({"sample": sample["token"], "missing_file": str(path)})

    report = {
        "dataroot": str(root),
        "version": nusc.version,
        "scene_count": len(nusc.scene),
        "sample_count": len(nusc.sample),
        "sample_data_count": len(nusc.sample_data),
        "first_scene": nusc.scene[0]["name"] if nusc.scene else None,
        "referenced_keyframe_files_checked": len(nusc.sample) * len(required_channels),
        "missing": missing,
    }
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    expected = (10, 404, 31206, "scene-0061")
    actual = (
        report["scene_count"], report["sample_count"],
        report["sample_data_count"], report["first_scene"],
    )
    if actual != expected or missing:
        raise SystemExit(
            f"nuScenes mini verification failed: expected {expected}, got {actual}; "
            f"missing entries={len(missing)}"
        )


if __name__ == "__main__":
    main()
