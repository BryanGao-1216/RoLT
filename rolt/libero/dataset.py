# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Derived from NVlabs VLA-0 (https://github.com/NVlabs/vla0), CC BY-NC 4.0.
# Derived from vla0-trl (https://github.com/MilkClouds/vla0-trl), CC BY-NC 4.0.
"""LIBERO (LeRobot format) as chat samples whose answer is a plan for the next `horizon` control steps."""

from __future__ import annotations

import inspect
import logging
import random
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from einops import rearrange
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import ColorJitter

from . import plan_codec

logger: logging.Logger = logging.getLogger(__name__)

# (agentview / third-person, wrist) camera keys for LeRobot v2.1 and v3.0 LIBERO datasets.
V2_CAMERAS = ("image", "wrist_image")
V3_CAMERAS = ("observation.images.image", "observation.images.image2")


def _resolve_cameras(meta: LeRobotDatasetMetadata, cameras: Sequence[str] | None) -> tuple[str, ...]:
    if cameras:
        return tuple(cameras)
    features = getattr(meta, "features", {}) or {}
    if all(c in features for c in V2_CAMERAS):
        return V2_CAMERAS
    if all(c in features for c in V3_CAMERAS):
        return V3_CAMERAS
    cam_keys = tuple(getattr(meta, "camera_keys", ()) or ())
    if cam_keys:
        return cam_keys
    raise ValueError(f"Could not detect camera keys from dataset features: {sorted(features)}")


def color_jitter(rgb: np.ndarray, brightness: float, contrast: float, saturation: float, hue: float) -> np.ndarray:
    """(history, cams, H, W, 3) float in [0, 255] -> uint8, same jitter for every frame and camera."""
    tensor = rearrange(torch.from_numpy(np.ascontiguousarray(rgb)), "... h w c -> ... c h w").contiguous()
    tensor = tensor.float() / 255.0
    tensor = ColorJitter(brightness=brightness, contrast=contrast, saturation=saturation, hue=hue)(tensor)
    tensor = (tensor * 255.0).to(torch.uint8)
    return rearrange(tensor, "... c h w -> ... h w c").numpy()


class LiberoDataset(Dataset):
    """Items: ``messages``, ``images``, ``target`` (plan text) and, with a forced start, ``prefix`` (loss-masked)."""

    def __init__(
        self,
        root: str,
        *,
        history: int,
        history_stride: int,
        brightness: float,
        contrast: float,
        saturation: float,
        hue: float,
        tau: float,
        rot_per_mm: float,
        control_hz: float,
        plan_horizon: int,
        forced_start_max: int = 0,
        forced_start_prob: float = 0.5,
        cameras: Sequence[str] | None = None,
        video_backend: str | None = "pyav",
        repo_id: str | None = None,
    ) -> None:
        self.history = history
        self.jitter = (brightness, contrast, saturation, hue)
        self.tau = tau
        self.rot_per_mm = rot_per_mm
        self.plan_horizon = plan_horizon
        self.forced_start_max = int(forced_start_max)
        self.forced_start_prob = float(forced_start_prob)
        self.system_prompt = plan_codec.system_prompt(control_hz, plan_horizon)

        if repo_id is None:
            repo_id = f"local/{Path(root).resolve().name}" if Path(root).is_dir() else "physical-intelligence/libero"
        meta = LeRobotDatasetMetadata(repo_id=repo_id, root=root)
        self.cameras = _resolve_cameras(meta, cameras)
        fps = float(meta.fps)
        offsets = [-x * history_stride / fps for x in range(history - 1, -1, -1)]
        ds_kwargs: dict = {
            "repo_id": repo_id,
            "root": root,
            "delta_timestamps": {cam: list(offsets) for cam in self.cameras},
        }
        if video_backend and "video_backend" in inspect.signature(LeRobotDataset.__init__).parameters:
            ds_kwargs["video_backend"] = video_backend
        self.dataset = LeRobotDataset(**ds_kwargs)
        self.commands = self._load_commands(root)
        logger.info(
            "LiberoDataset: root=%s len=%d episodes=%d fps=%s cameras=%s version=%s",
            root,
            len(self.dataset),
            len(self.commands),
            fps,
            self.cameras,
            meta.info.get("codebase_version", "unknown"),
        )

    @staticmethod
    def _load_commands(root: str) -> dict[int, np.ndarray]:
        """Delta commands of every episode (supports both LeRobot v2 episode_*.parquet and v3 file-*.parquet)."""
        files = sorted(Path(root).glob("data/chunk-*/*.parquet"))
        if not files:
            raise FileNotFoundError(f"no parquet files under {root}/data")
        schema_names = set(pq.read_schema(files[0]).names)
        action_col = "action" if "action" in schema_names else "actions"
        if action_col not in schema_names:
            raise KeyError(f"no 'action' or 'actions' column in {files[0]} (columns: {sorted(schema_names)})")
        has_frame_index = "frame_index" in schema_names
        cols = ["episode_index", action_col] + (["frame_index"] if has_frame_index else [])

        chunks: dict[int, list[tuple[np.ndarray | None, np.ndarray]]] = {}
        for path in files:
            df = pd.read_parquet(path, columns=cols)
            for ep_id, group in df.groupby("episode_index", sort=False):
                fi = group["frame_index"].to_numpy() if has_frame_index else None
                act = np.stack(group[action_col].to_numpy()).astype(np.float64)
                chunks.setdefault(int(ep_id), []).append((fi, act))

        out: dict[int, np.ndarray] = {}
        for ep_id, parts in chunks.items():
            if len(parts) == 1:
                fi, act = parts[0]
            else:
                act = np.concatenate([a for _, a in parts], axis=0)
                fi = np.concatenate([f for f, _ in parts], axis=0) if has_frame_index else None
            if fi is not None and not np.all(fi[:-1] <= fi[1:]):
                act = act[np.argsort(fi)]
            out[ep_id] = act
        return out

    def _plan_text(self, sample: dict, k: int) -> tuple[str | None, str]:
        """(forced start or None, target) at frame t; a keyframe is forced at ``k`` so the target starts with it."""
        actions = self.commands[int(sample["episode_index"])]
        grip = np.where(actions[:, -1] > 0, 1.0, -1.0)
        t = int(sample["frame_index"])
        # encode() is relative to its start frame, so integrate from zero.
        pos, rotvec = plan_codec.commanded_path(np.zeros(3), np.zeros(3), actions)
        end = t + self.plan_horizon + 1
        pos, rotvec, grip = pos[:end], rotvec[:end], grip[:end]
        if k > 0 and end <= len(actions):
            target = plan_codec.encode(pos, rotvec, grip, t, self.tau, self.rot_per_mm, forced=[k])
            prefix = plan_codec.forced_start_text(pos[t : t + k + 1], rotvec[t : t + k + 1], grip[t : t + k],
                                                  self.tau, self.rot_per_mm)  # fmt: skip
            if target.startswith(prefix):
                return prefix, target
        return None, plan_codec.encode(pos, rotvec, grip, t, self.tau, self.rot_per_mm)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> dict:
        sample = self.dataset[idx]
        frames = []
        for cam in self.cameras:
            img = sample[cam]
            if img.ndim == 3:
                img = img.unsqueeze(0)
            frames.append(rearrange(img * 255.0, "hi c h w -> hi 1 h w c"))
        rgb = color_jitter(torch.cat(frames, dim=1).numpy(), *self.jitter)
        # history-major, then camera: the order the "Picture N:" labels refer to
        images = [Image.fromarray(rgb[j][c]) for j in range(rgb.shape[0]) for c in range(rgb.shape[1])]

        k = 0
        if self.forced_start_max and int(sample["frame_index"]) > 0 and random.random() < self.forced_start_prob:
            k = random.randint(1, self.forced_start_max)
        prefix, target = self._plan_text(sample, k)

        messages = [
            {"role": "system", "content": [{"type": "text", "text": self.system_prompt}]},
            {"role": "user", "content": [{"type": "image"} for _ in images] + [{"type": "text", "text": sample["task"]}]},
            {"role": "assistant", "content": [{"type": "text", "text": target}]},
        ]
        out = {"messages": messages, "images": images, "target": target}
        if prefix:
            out["prefix"] = prefix
        return out
