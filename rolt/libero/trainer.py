# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Derived from NVlabs VLA-0 (https://github.com/NVlabs/vla0), CC BY-NC 4.0.
# Derived from vla0-trl (https://github.com/MilkClouds/vla0-trl), CC BY-NC 4.0.
"""Training arguments and the SFT trainer (Muon optimizer, resume from weights-only checkpoints)."""

from __future__ import annotations

import argparse
import functools
import inspect
import json
import logging
import os
import sys
from dataclasses import dataclass, field, fields

import torch
import yaml
from transformers import HfArgumentParser, Trainer, TrainingArguments
from transformers.trainer import TRAINING_ARGS_NAME
from transformers.trainer_utils import get_last_checkpoint

from .model import plan_loss
from .muon import Muon, split_params

logger: logging.Logger = logging.getLogger(__name__)

RESUME_REWARMUP_STEPS = 200


@dataclass
class LiberoArguments:
    model_id: str = field(default="Qwen/Qwen3.5-0.8B", metadata={"help": "HF id or local dir"})
    root: str = field(default="data/libero", metadata={"help": "LIBERO LeRobot (v2 or v3) dataset dir"})
    cameras: list[str] | None = field(default=None, metadata={"help": "optional camera key override [agentview, wrist]"})
    video_backend: str | None = field(default="pyav", metadata={"help": "LeRobot video backend (pyav or torchcodec)"})
    history: int = 2
    history_stride: int = field(default=4, metadata={"help": "dataset frames between history frames"})
    brightness: float = 0.2
    contrast: float = 0.2
    saturation: float = 0.2
    hue: float = 0.05
    tau: float = field(default=25.0, metadata={"help": "keyframe tolerance (mm)"})
    rot_per_mm: float = field(default=0.5, metadata={"help": "degrees of rotation counted as 1 mm"})
    control_hz: float = 20.0
    plan_horizon: int = 8
    max_new_tokens: int = field(default=200, metadata={"help": "generation cap at eval"})
    forced_start_max: int = field(default=0, metadata={"help": "forced start K ~ U[1, max] (0: off)"})
    forced_start_prob: float = field(default=0.5, metadata={"help": "fraction of non-first frames with a forced start"})
    swanlab_project: str | None = field(default=None, metadata={"help": "SwanLab project name (sets SWANLAB_PROJECT)"})
    swanlab_mode: str | None = field(default=None, metadata={"help": "SwanLab mode: cloud, local, or disabled"})

    def stats(self) -> dict:
        """Written next to the checkpoint as dataset_stats.json; the evaluator reads it."""
        return {
            "history": self.history,
            "history_stride": self.history_stride,
            "plan": {
                "tau": self.tau,
                "rot_per_mm": self.rot_per_mm,
                "control_hz": self.control_hz,
                "horizon": self.plan_horizon,
                "max_new_tokens": self.max_new_tokens,
            },
        }


def parse_args_and_config(
    dataclass_types=(LiberoArguments, TrainingArguments), args: list[str] | None = None
) -> tuple:
    """Parse ``--config <yaml>`` plus CLI overrides (drop-in replacement for TrlParser without requiring trl)."""
    argv = list(sys.argv[1:] if args is None else args)
    cfg_parser = argparse.ArgumentParser(add_help=False)
    cfg_parser.add_argument("--config", type=str, default=None)
    cfg_ns, remaining = cfg_parser.parse_known_args(argv)

    parser = HfArgumentParser(dataclass_types)
    if cfg_ns.config:
        with open(cfg_ns.config) as f:
            raw = yaml.safe_load(f) or {}
        valid_keys = {f.name for dt in dataclass_types for f in fields(dt)}
        # TrainingArguments expects resume_from_checkpoint as str | None, while YAML may set bool true/false.
        if isinstance(raw.get("resume_from_checkpoint"), bool):
            raw["resume_from_checkpoint"] = "true" if raw["resume_from_checkpoint"] else None
        defaults = {k: v for k, v in raw.items() if k in valid_keys}
        unknown = sorted(set(raw) - valid_keys)
        if unknown:
            logger.warning("Ignoring unknown config keys in %s: %s", cfg_ns.config, unknown)
        # Build CLI tokens for YAML defaults so explicit CLI flags override them cleanly.
        cli_from_cfg: list[str] = []
        for k, v in defaults.items():
            if v is None:
                continue
            flag = f"--{k}"
            if isinstance(v, bool):
                cli_from_cfg.extend([flag, "true" if v else "false"])
            elif isinstance(v, dict):
                cli_from_cfg.extend([flag, json.dumps(v)])
            elif isinstance(v, list):
                cli_from_cfg.append(flag)
                cli_from_cfg.extend(str(item) for item in v)
            else:
                cli_from_cfg.extend([flag, str(v)])
        remaining = cli_from_cfg + remaining
    return parser.parse_args_into_dataclasses(args=remaining)


def resolve_resume(training_args) -> str | None:
    """``resume_from_checkpoint: true`` resumes from the newest checkpoint if there is one, else starts fresh."""
    requested = training_args.resume_from_checkpoint
    if requested in (None, False) or str(requested).lower() == "false":
        return None
    if isinstance(requested, str) and requested.lower() != "true":
        return requested
    if not os.path.isdir(training_args.output_dir):
        return None
    return get_last_checkpoint(training_args.output_dir)


class RoltTrainer(Trainer):
    def _save(self, output_dir: str | None = None, state_dict: dict | None = None) -> None:
        """Save canonical keys (avoids transformers 5.5 renaming model.visual.* -> model.language_model.visual.*)."""
        output_dir = output_dir if output_dir is not None else self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        unwrapped = self.accelerator.unwrap_model(self.model, keep_torch_compile=False)
        save_kwargs: dict = {}
        if state_dict is not None:
            save_kwargs["state_dict"] = state_dict
        if "save_original_format" in inspect.signature(unwrapped.save_pretrained).parameters:
            save_kwargs["save_original_format"] = False
        unwrapped.save_pretrained(output_dir, **save_kwargs)
        if self.processing_class is not None:
            self.processing_class.save_pretrained(output_dir)
        torch.save(self.args, os.path.join(output_dir, TRAINING_ARGS_NAME))

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if not model.training or return_outputs:
            return super().compute_loss(
                model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
            )
        loss = plan_loss(model, inputs, num_items_in_batch)
        if self.args.average_tokens_across_devices and num_items_in_batch is not None:
            loss = loss * (self.accelerator.num_processes if self.args.n_gpu <= 1 else self.args.n_gpu)
        return loss

    def create_optimizer(self, model=None):
        if self.optimizer is None:
            args = self.args
            muon, adamw = split_params(self.model if model is None else model)
            logger.info("Muon on %d matrices, AdamW on %d tensors", len(muon), len(adamw))
            self.optimizer = Muon(
                muon,
                adamw,
                lr=args.learning_rate,
                weight_decay=args.weight_decay,
                momentum=0.95,
                betas=(args.adam_beta1, args.adam_beta2),
                eps=args.adam_epsilon,
            )
        return self.optimizer

    def _load_optimizer_and_scheduler(self, checkpoint):
        """Weights-only checkpoints: advance the LR schedule to the resumed step, then re-warm it linearly."""
        super()._load_optimizer_and_scheduler(checkpoint)
        if checkpoint is None or os.path.isfile(os.path.join(checkpoint, "scheduler.pt")):
            return
        with open(os.path.join(checkpoint, "trainer_state.json")) as f:
            step = int(json.load(f).get("global_step", 0))
        if step <= 0 or self.lr_scheduler is None:
            return
        for _ in range(step):
            self.lr_scheduler.step()
        # accelerate's scheduler wrapper forwards reads but not writes: patch the innermost LambdaLR
        inner = self.lr_scheduler
        while hasattr(inner, "scheduler"):
            inner = inner.scheduler

        def ramp(i: int, f=None) -> float:
            return min(1.0, max(0.0, (i - step + 1) / RESUME_REWARMUP_STEPS)) * f(i)

        inner.lr_lambdas = [functools.partial(ramp, f=f) for f in inner.lr_lambdas]
        for g, f in zip(self.optimizer.param_groups, inner.lr_lambdas):
            g["lr"] = g["initial_lr"] * f(step)
        logger.info("Resumed weights-only checkpoint at step %d; LR re-warmup over %d steps", step, RESUME_REWARMUP_STEPS)
