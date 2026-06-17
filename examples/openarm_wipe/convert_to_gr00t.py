#!/usr/bin/env python
"""Convert an openarm LeRobot v2.1 dataset into the GR00T-LeRobot flavor.

The source datasets (collected for openpi/pi0) store camera frames as PNG bytes
*inside* the parquet files and have no `videos/` folder.  GR00T instead decodes
mp4 files, so this script:

  1. extracts each camera column  -> mp4  (videos/chunk-XXX/observation.images.<name>/)
  2. rewrites the parquet         -> same rows, image columns removed
  3. rewrites meta/info.json      -> camera features re-typed as "video"
  4. writes meta/modality.json    -> GR00T state/action/video/annotation map
  5. writes meta/stats.json       -> per-column normalization statistics

Force/torque (`wrench`) is deliberately NOT mapped into the model state, matching
the openpi `0608_wipe` run.  The column stays in the parquet but is never read.

Usage
-----
    uv run --no-project \
        --with av --with pillow --with pandas --with pyarrow --with numpy --with tqdm \
        python convert_to_gr00t.py \
        --src /home/kimminju/data/0608_wipe_lerobot \
        --dst /home/kimminju/data/0608_wipe_gr00t
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import av
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Dataset-specific layout.  Edit here if your columns differ.
# ---------------------------------------------------------------------------

# source parquet column  ->  GR00T camera name (stored as observation.images.<name>)
CAMERA_MAP = {
    "image": "front",
    "left_wrist_image": "wrist",
    "center_image": "center",
}

# openarm single left arm: 7 joints + 1 gripper, packed in the `state`/`actions` columns
STATE_GROUPS = {"arm": (0, 7), "gripper": (7, 8)}
ACTION_GROUPS = {"arm": (0, 7), "gripper": (7, 8)}

STATE_COLUMN = "state"
ACTION_COLUMN = "actions"

VIDEO_CODEC = "libx264"
VIDEO_PIX_FMT = "yuv420p"
VIDEO_CRF = 20  # 0=lossless, 23=default; 20 keeps fine detail while staying small

VIDEO_PATH_TEMPLATE = (
    "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
)


# ---------------------------------------------------------------------------
# Per-episode conversion (runs in worker processes)
# ---------------------------------------------------------------------------


def _decode_png(cell) -> np.ndarray:
    """HuggingFace image cell ({'bytes': ...}) -> uint8 RGB array (H, W, 3)."""
    raw = cell["bytes"] if isinstance(cell, dict) else cell
    return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))


def _encode_video(frames: list[np.ndarray], out_path: Path, fps: int) -> None:
    """Encode a list of RGB frames to an mp4 (frame i == row i)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    height, width = frames[0].shape[:2]

    container = av.open(str(out_path), mode="w")
    try:
        stream = container.add_stream(VIDEO_CODEC, rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = VIDEO_PIX_FMT
        stream.options = {"crf": str(VIDEO_CRF)}

        for frame in frames:
            video_frame = av.VideoFrame.from_ndarray(frame, format="rgb24")
            container.mux(stream.encode(video_frame))
        container.mux(stream.encode())  # flush
    finally:
        container.close()


def convert_episode(src_parquet: Path, dst_root: Path, chunk_size: int, fps: int) -> int:
    """Convert one episode parquet; returns the number of frames written."""
    episode_index = int(src_parquet.stem.split("_")[-1])
    chunk_idx = episode_index // chunk_size

    df = pd.read_parquet(src_parquet)

    # 1. camera columns -> mp4
    for column, cam_name in CAMERA_MAP.items():
        frames = [_decode_png(cell) for cell in df[column]]
        video_path = dst_root / VIDEO_PATH_TEMPLATE.format(
            episode_chunk=chunk_idx,
            video_key=f"observation.images.{cam_name}",
            episode_index=episode_index,
        )
        _encode_video(frames, video_path, fps)

    # 2. parquet without image columns
    df = df.drop(columns=list(CAMERA_MAP.keys()))
    dst_parquet = dst_root / "data" / f"chunk-{chunk_idx:03d}" / src_parquet.name
    dst_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(dst_parquet, index=False)

    return len(df)


# ---------------------------------------------------------------------------
# Metadata builders
# ---------------------------------------------------------------------------


def build_info(src_info: dict, fps: int, num_episodes: int) -> dict:
    """Copy info.json but re-type camera features as GR00T video features."""
    info = dict(src_info)
    features = dict(src_info["features"])

    for column, cam_name in CAMERA_MAP.items():
        height, width = features[column]["shape"][:2]
        del features[column]
        features[f"observation.images.{cam_name}"] = {
            "dtype": "video",
            "shape": [height, width, 3],
            "names": ["height", "width", "channels"],
            "info": {
                "video.height": height,
                "video.width": width,
                "video.codec": "h264",
                "video.pix_fmt": VIDEO_PIX_FMT,
                "video.is_depth_map": False,
                "video.fps": fps,
                "video.channels": 3,
                "has_audio": False,
            },
        }

    info["features"] = features
    info["total_videos"] = num_episodes * len(CAMERA_MAP)
    info["video_path"] = VIDEO_PATH_TEMPLATE
    return info


def build_modality_json() -> dict:
    """GR00T modality map.  state/action reuse the existing parquet columns."""
    return {
        "state": {
            name: {"start": s, "end": e, "original_key": STATE_COLUMN}
            for name, (s, e) in STATE_GROUPS.items()
        },
        "action": {
            name: {"start": s, "end": e, "original_key": ACTION_COLUMN}
            for name, (s, e) in ACTION_GROUPS.items()
        },
        "video": {
            cam_name: {"original_key": f"observation.images.{cam_name}"}
            for cam_name in CAMERA_MAP.values()
        },
        "annotation": {
            "human.task_description": {"original_key": "task_index"},
        },
    }


def compute_stats(dst_root: Path, info: dict) -> dict:
    """Per-column mean/std/min/max/q01/q99 over all float features.

    Matches gr00t/data/stats.py so the loader's normalization sees the same layout.
    """
    float_features = [
        name for name, feat in info["features"].items() if "float" in feat["dtype"]
    ]
    parquet_files = sorted((dst_root / "data").rglob("*.parquet"))
    frames = pd.concat(
        [pd.read_parquet(p, columns=float_features) for p in parquet_files], axis=0
    )

    stats = {}
    for feature in float_features:
        values = np.vstack([np.asarray(x, dtype=np.float32) for x in frames[feature]])
        stats[feature] = {
            "mean": np.mean(values, axis=0).tolist(),
            "std": np.std(values, axis=0).tolist(),
            "min": np.min(values, axis=0).tolist(),
            "max": np.max(values, axis=0).tolist(),
            "q01": np.quantile(values, 0.01, axis=0).tolist(),
            "q99": np.quantile(values, 0.99, axis=0).tolist(),
        }
    return stats


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True, help="source LeRobot dataset root")
    parser.add_argument("--dst", type=Path, required=True, help="output GR00T dataset root")
    parser.add_argument("--workers", type=int, default=8, help="parallel episode workers")
    parser.add_argument("--limit", type=int, default=0, help="convert only N episodes (0 = all; for smoke tests)")
    args = parser.parse_args()

    src, dst = args.src, args.dst
    src_meta = json.loads((src / "meta" / "info.json").read_text())
    fps = src_meta["fps"]
    chunk_size = src_meta["chunks_size"]

    episodes = sorted((src / "data").rglob("episode_*.parquet"))
    if args.limit:
        episodes = episodes[: args.limit]
    print(f"Converting {len(episodes)} episodes  {src}  ->  {dst}")

    # 1-2. videos + parquet (parallel over episodes)
    (dst / "data").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(convert_episode, ep, dst, chunk_size, fps): ep for ep in episodes
        }
        for future in tqdm(as_completed(futures), total=len(futures), desc="episodes"):
            future.result()  # surface worker errors

    # 3-4. metadata
    meta_dst = dst / "meta"
    meta_dst.mkdir(parents=True, exist_ok=True)
    info = build_info(src_meta, fps, len(episodes))
    (meta_dst / "info.json").write_text(json.dumps(info, indent=4))
    (meta_dst / "modality.json").write_text(json.dumps(build_modality_json(), indent=4))
    for name in ("episodes.jsonl", "tasks.jsonl", "episodes_stats.jsonl"):
        if (src / "meta" / name).exists():
            shutil.copy2(src / "meta" / name, meta_dst / name)

    # 5. stats (read back the freshly written, image-free parquet)
    print("Computing dataset statistics ...")
    stats = compute_stats(dst, info)
    (meta_dst / "stats.json").write_text(json.dumps(stats, indent=4))

    print(f"Done. GR00T dataset ready at: {dst}")


if __name__ == "__main__":
    main()
