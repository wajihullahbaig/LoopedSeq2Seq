"""End-to-end GPU FP16 training, sample logging, auto-resume, and InferenceEngine test."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from looped_seq2seq.config import ExperimentConfig
from looped_seq2seq.inference import InferenceEngine
from looped_seq2seq.training.trainer import Trainer

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")


def test_e2e_train_resume_and_inference(tmp_path: Path) -> None:
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "smoke_reasoning.yaml"
    out_dir = tmp_path / "run_e2e"
    cfg = ExperimentConfig.from_yaml(cfg_path).with_overrides(
        [
            f"train.output_dir={out_dir.as_posix()}",
            "optim.total_steps=40",
            "train.eval_every=20",
            "train.log_every=10",
            "train.save_every=20",
            "train.sample_log_every=20",
            "train.num_gen_samples=16",
            "train.eval_batches=4",
            "train.eval_extra_loops=[2, 6]",
        ]
    )

    trainer = Trainer(cfg)
    summary1 = trainer.train()
    assert summary1["step"] == 40
    assert summary1["nan_loss_events"] == 0
    assert summary1["samples_seen"] > 0

    # Verify logger, metrics, TensorBoard, and sample logs exist & contain expected namespaces.
    assert (out_dir / "train.log").exists()
    assert (out_dir / "metrics.jsonl").exists()
    assert (out_dir / "samples_train.jsonl").exists()
    assert (out_dir / "samples_eval.jsonl").exists()
    assert len(list((out_dir / "tb").glob("events.out.tfevents.*"))) >= 1

    records = [
        json.loads(line)
        for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    train_losses = [r["train/loss"] for r in records if "train/loss" in r and r["train/loss"] is not None]
    assert len(train_losses) >= 3
    assert train_losses[-1] < train_losses[0], f"Loss did not decrease: {train_losses}"
    assert any("novelty/contraction_loss" in r for r in records)
    assert any("depth_scaling/T6_loss" in r for r in records)

    # Resumability check: extend to 60 steps using --resume auto.
    cfg_resume = cfg.with_overrides(["optim.total_steps=60"])
    trainer2 = Trainer(cfg_resume)
    resumed = trainer2.resume_from("auto")
    assert resumed is True
    assert trainer2.step == 40
    assert trainer2.samples_seen == summary1["samples_seen"]
    summary2 = trainer2.train()
    assert summary2["step"] == 60
    assert summary2["samples_seen"] > summary1["samples_seen"]

    # Standalone InferenceEngine check (recovers config directly from checkpoint).
    ckpt = out_dir / "checkpoints" / "step_0000060.pt"
    assert ckpt.exists()
    inf_dir = tmp_path / "inf_logs"
    engine = InferenceEngine.from_checkpoint(checkpoint_path=ckpt, log_dir=inf_dir)
    try:
        results = engine.predict(
            ["3+4-1+2-1", "9-3+2-1+0"],
            max_new_tokens=8,
            enc_loops=8,
            dec_loops=8,
        )
    finally:
        engine.close()

    assert len(results) == 2
    assert results[0].enc_loops == 8 and results[0].dec_loops == 8
    assert isinstance(results[0].pred_text, str)
    assert (inf_dir / "inference.log").exists()
    assert (inf_dir / "samples_inference.jsonl").exists()
    inf_lines = (inf_dir / "samples_inference.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(inf_lines) == 2
