#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Derived from NVlabs VLA-0 (https://github.com/NVlabs/vla0), CC BY-NC 4.0.
"""Train RoLT on LIBERO.

    torchrun --nproc-per-node 8 scripts/train_libero.py --config configs/libero.yaml

Keep the global batch at 384 when changing the GPU count. Config keys can be overridden on the command line.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rolt.libero.collator import Collator  # noqa: E402
from rolt.libero.dataset import LiberoDataset  # noqa: E402
from rolt.libero.model import load_model, load_processor  # noqa: E402
from rolt.libero.trainer import LiberoArguments, parse_args_and_config, resolve_resume, RoltTrainer  # noqa: E402
from transformers import TrainingArguments  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def write_stats(output_dir: str, stats: dict) -> None:
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "dataset_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)


def main() -> None:
    args, training_args = parse_args_and_config((LiberoArguments, TrainingArguments))
    training_args.dataloader_drop_last = True
    training_args.dataloader_persistent_workers = training_args.dataloader_num_workers > 0
    training_args.dataloader_pin_memory = training_args.dataloader_num_workers == 0
    # The collator builds the multimodal batch itself; keep all dataset columns intact.
    training_args.remove_unused_columns = False
    if training_args.ddp_find_unused_parameters is None:
        training_args.ddp_find_unused_parameters = False

    callbacks = []
    report_to = training_args.report_to
    if isinstance(report_to, str):
        report_to = [report_to]
    else:
        report_to = list(report_to or [])
    if "swanlab" in report_to:
        # Use swanlab's own Transformers callback directly (transformers 5.5's built-in callback calls
        # swanlab.get_run() before init, which raises RuntimeError in swanlab >= 0.10).
        from swanlab.integration.transformers import SwanLabCallback

        report_to = [r for r in report_to if r != "swanlab"]
        training_args.report_to = report_to
        swanlab_cb = SwanLabCallback(
            project=os.environ.get("SWANLAB_PROJECT") or args.swanlab_project,
            experiment_name=training_args.run_name,
            mode=os.environ.get("SWANLAB_MODE") or args.swanlab_mode,
        )
        callbacks.append(swanlab_cb)

    model = load_model(args.model_id)
    processor = load_processor(args.model_id)
    dataset = LiberoDataset(
        args.root,
        history=args.history,
        history_stride=args.history_stride,
        brightness=args.brightness,
        contrast=args.contrast,
        saturation=args.saturation,
        hue=args.hue,
        tau=args.tau,
        rot_per_mm=args.rot_per_mm,
        control_hz=args.control_hz,
        plan_horizon=args.plan_horizon,
        forced_start_max=args.forced_start_max,
        forced_start_prob=args.forced_start_prob,
        cameras=args.cameras,
        video_backend=args.video_backend,
    )
    if int(os.environ.get("RANK", "0")) == 0:
        write_stats(training_args.output_dir, args.stats())

    trainer = RoltTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=Collator(processor),
        processing_class=processor,
        callbacks=callbacks,
    )
    trainer.train(resume_from_checkpoint=resolve_resume(training_args))

    final_dir = os.path.join(training_args.output_dir, "final")
    trainer.save_model(final_dir)
    if trainer.is_world_process_zero():
        processor.save_pretrained(final_dir)
        write_stats(final_dir, args.stats())


if __name__ == "__main__":
    main()
