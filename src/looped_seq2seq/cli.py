"""Command-line interface for training, evaluation, inference, and GPU VRAM profiling."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Optional

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import torch

from looped_seq2seq.config import ExperimentConfig
from looped_seq2seq.data.datasets import download_all_datasets
from looped_seq2seq.inference import InferenceEngine
from looped_seq2seq.logging_utils import inspect_gpu_vram, setup_logger
from looped_seq2seq.metrics.plotter import plot_depth_sweep, plot_metrics_from_jsonl
from looped_seq2seq.model.seq2seq import LoopedSeq2SeqModel
from looped_seq2seq.precision.fp16_guard import NumericalGuard, PrecisionManager
from looped_seq2seq.training.trainer import Trainer, build_optimizer


def _cmd_train(args: argparse.Namespace) -> None:
    cfg = ExperimentConfig.from_yaml(args.config)
    if args.override:
        cfg = cfg.with_overrides(args.override)
    trainer = Trainer(cfg)
    if args.resume:
        trainer.resume_from(args.resume)
    trainer.train()


def _cmd_eval(args: argparse.Namespace) -> None:
    cfg = ExperimentConfig.from_yaml(args.config)
    if args.override:
        cfg = cfg.with_overrides(args.override)
    trainer = Trainer(cfg)
    trainer.resume_from(args.checkpoint)
    metrics = trainer.evaluate(
        enc_loops=args.enc_loops,
        dec_loops=args.dec_loops,
        run_generation=True,
        log_samples=True,
    )
    rows = [(k, f"{v:.4f}") for k, v in metrics.items()]
    trainer.tracker.log_table(
        f"Eval (enc_loops={args.enc_loops or cfg.model.encoder_loop.eval_loops}, "
        f"dec_loops={args.dec_loops or cfg.model.decoder_loop.eval_loops})",
        rows,
    )
    trainer.tracker.close()


def _cmd_generate(args: argparse.Namespace) -> None:
    texts: list[str] = []
    if args.text is not None:
        texts.append(args.text)
    if args.input_file is not None:
        lines = Path(args.input_file).read_text(encoding="utf-8").splitlines()
        texts.extend(line.strip() for line in lines if line.strip())
    if not texts:
        raise ValueError("Provide --text or --input-file with at least one non-empty line.")

    log_dir = args.log_dir if args.log_dir is not None else str(Path(args.checkpoint).parent.parent)
    engine = InferenceEngine.from_checkpoint(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        log_dir=log_dir,
    )
    try:
        results = engine.predict(
            texts=texts,
            max_new_tokens=args.max_new_tokens,
            enc_loops=args.enc_loops,
            dec_loops=args.dec_loops,
            temperature=args.temperature,
            top_p=args.top_p,
            early_exit=args.early_exit,
            repetition_penalty=args.repetition_penalty,
            no_repeat_ngram_size=args.no_repeat_ngram_size,
        )
        if args.output_file is not None:
            out_path = Path(args.output_file)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with out_path.open("w", encoding="utf-8") as fh:
                for res in results:
                    fh.write(
                        json.dumps(
                            {
                                "src": res.src_text,
                                "pred": res.pred_text,
                                "enc_loops": res.enc_loops,
                                "dec_loops": res.dec_loops,
                                "latency_ms": round(res.latency_ms, 3),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            engine.logger.info("Wrote %d inference predictions to %s", len(results), out_path)
    finally:
        engine.close()


def _cmd_profile_vram(args: argparse.Namespace) -> None:
    logger = setup_logger("looped_seq2seq.profile")
    cfg = ExperimentConfig.from_yaml(args.config)
    if args.override:
        cfg = cfg.with_overrides(args.override)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("profile-vram requires a CUDA GPU")

    report = inspect_gpu_vram(device, logger)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model = LoopedSeq2SeqModel(cfg.model).to(device)
    precision = PrecisionManager(cfg.precision, device)
    guard = NumericalGuard(cfg.precision, device)
    optimizer = build_optimizer(model, cfg)

    batch_size = cfg.train.batch_size
    src_len = cfg.data.max_src_len
    tgt_len = cfg.data.max_tgt_len
    enc_loops = cfg.model.encoder_loop.train_loops_max
    dec_loops = cfg.model.decoder_loop.train_loops_max

    src_ids = torch.randint(4, cfg.model.vocab_size, (batch_size, src_len), device=device)
    src_mask = torch.ones((batch_size, src_len), device=device, dtype=torch.bool)
    tgt_ids = torch.randint(4, cfg.model.vocab_size, (batch_size, tgt_len), device=device)
    tgt_mask = torch.ones((batch_size, tgt_len), device=device, dtype=torch.bool)
    labels = torch.randint(4, cfg.model.vocab_size, (batch_size, tgt_len), device=device)

    model.train()
    times: list[float] = []
    last_loss = float("nan")
    for step_idx in range(args.steps):
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        with precision.autocast():
            out = model(
                src_ids=src_ids,
                src_mask=src_mask,
                tgt_ids=tgt_ids,
                tgt_mask=tgt_mask,
                labels=labels,
                enc_loops=enc_loops,
                dec_loops=dec_loops,
                label_smoothing=cfg.optim.label_smoothing,
            )
        assert out.loss is not None
        assert guard.check_loss_finite(out.loss, optimizer), f"Non-finite loss at step {step_idx}"
        guard.backward(out.loss)
        health = guard.step_optimizer(model, optimizer)
        torch.cuda.synchronize(device)
        times.append(time.perf_counter() - t0)
        last_loss = float(out.loss.detach().item())
        logger.info(
            "profile step %d/%d | loss=%.4f skipped=%s scale=%.0f time=%.1fms",
            step_idx + 1,
            args.steps,
            last_loss,
            health.step_skipped,
            health.grad_scale,
            times[-1] * 1000.0,
        )

    ps = model.parameter_summary()
    peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    steady_ms = (sum(times[1:]) / len(times[1:])) * 1000.0 if len(times) > 1 else times[0] * 1000.0
    toks_per_step = batch_size * (src_len + tgt_len)
    toks_per_sec = toks_per_step / (steady_ms / 1000.0)

    logger.info("=== VRAM Profile Summary ===")
    logger.info("GPU                  : %s (cc %s)", report.device_name, report.compute_capability)
    logger.info("Total / Free VRAM    : %.2f / %.2f GiB", report.total_gb, report.free_gb)
    logger.info(
        "Peak Allocated VRAM  : %.2f GiB (%.1f%% of total)",
        peak_vram_gb,
        100.0 * peak_vram_gb / report.total_gb,
    )
    logger.info("Headroom vs Total    : %.2f GiB", report.total_gb - peak_vram_gb)
    logger.info("Headroom vs Free     : %.2f GiB", report.free_gb - peak_vram_gb)
    logger.info("Precision            : %s", precision.effective_dtype)
    logger.info("Physical Params      : %s", f"{ps['physical_params']:,}")
    logger.info("Effective Params     : %s", f"{ps['effective_params_at_eval_loops']:,}")
    logger.info("Effective Enc/Dec    : %d / %d layers", ps["effective_enc_layers"], ps["effective_dec_layers"])
    logger.info(
        "Batch x (Src+Tgt)    : %d x (%d+%d) at T=(%d,%d)",
        batch_size,
        src_len,
        tgt_len,
        enc_loops,
        dec_loops,
    )
    logger.info("Steady Step Time     : %.1f ms", steady_ms)
    logger.info("Throughput           : %s tok/s", f"{toks_per_sec:,.0f}")
    logger.info("Final Loss           : %.4f (finite=%s)", last_loss, torch.isfinite(torch.tensor(last_loss)).item())


def _cmd_download_dataset(args: argparse.Namespace) -> None:
    logger = setup_logger("looped_seq2seq.download")
    cfg = ExperimentConfig.from_yaml(args.config)
    if args.override:
        cfg = cfg.with_overrides(args.override)
    local_paths = download_all_datasets(cfg.data, logger=logger, vocab_size=cfg.model.vocab_size)
    for local_path in local_paths:
        logger.info("Dataset ready at %s", local_path)


def _cmd_plot_metrics(args: argparse.Namespace) -> None:
    logger = setup_logger("looped_seq2seq.plot")
    run_dir = Path(args.run_dir)
    jsonl_path = run_dir / "metrics.jsonl"
    plots_dir = Path(args.output_dir) if args.output_dir else (run_dir / "plots")
    paths = plot_metrics_from_jsonl(
        jsonl_path=jsonl_path,
        plots_dir=plots_dir,
        title_prefix=run_dir.name,
    )
    sweep_path = run_dir / "depth_sweep.json"
    if sweep_path.exists():
        sweep_data = json.loads(sweep_path.read_text(encoding="utf-8"))
        paths.append(plot_depth_sweep(sweep_data, plots_dir=plots_dir, title_prefix=run_dir.name))
    for p in paths:
        logger.info("Wrote plot %s", p)


def _cmd_eval_depths(args: argparse.Namespace) -> None:
    cfg = ExperimentConfig.from_yaml(args.config)
    if args.override:
        cfg = cfg.with_overrides(args.override)
    trainer = Trainer(cfg)
    trainer.resume_from(args.checkpoint)
    try:
        trainer.benchmark_loop_depths(
            symmetric_loops=args.loops,
            max_batches=args.max_batches,
        )
    finally:
        trainer.tracker.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="looped-seq2seq",
        description="Dual-Looped Seq2Seq Transformer CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Train a dual-looped Seq2Seq model (resumable)")
    p_train.add_argument("--config", required=True, help="Path to YAML config")
    p_train.add_argument("--resume", default=None, help="Checkpoint path or 'auto'")
    p_train.add_argument("--override", nargs="*", default=[], help="Dotted key=value overrides")
    p_train.set_defaults(func=_cmd_train)

    p_eval = sub.add_parser("eval", help="Evaluate a checkpoint")
    p_eval.add_argument("--config", required=True, help="Path to YAML config")
    p_eval.add_argument("--checkpoint", required=True, help="Path to checkpoint .pt")
    p_eval.add_argument("--enc-loops", type=int, default=None, help="Override encoder loops")
    p_eval.add_argument("--dec-loops", type=int, default=None, help="Override decoder loops")
    p_eval.add_argument("--override", nargs="*", default=[], help="Dotted key=value overrides")
    p_eval.set_defaults(func=_cmd_eval)

    p_gen = sub.add_parser("generate", help="Run inference from a checkpoint with sample logging")
    p_gen.add_argument("--checkpoint", required=True, help="Path to checkpoint .pt")
    p_gen.add_argument("--config", default=None, help="Optional YAML config override")
    p_gen.add_argument("--text", default=None, help="Single input text")
    p_gen.add_argument("--input-file", default=None, help="Text file with one input per line")
    p_gen.add_argument("--output-file", default=None, help="Optional JSONL output file")
    p_gen.add_argument("--log-dir", default=None, help="Directory for inference.log & samples_inference.jsonl")
    p_gen.add_argument("--max-new-tokens", type=int, default=64)
    p_gen.add_argument("--enc-loops", type=int, default=None)
    p_gen.add_argument("--dec-loops", type=int, default=None)
    p_gen.add_argument("--temperature", type=float, default=0.0)
    p_gen.add_argument("--top-p", type=float, default=1.0)
    p_gen.add_argument("--early-exit", action="store_true")
    p_gen.add_argument("--repetition-penalty", type=float, default=1.18)
    p_gen.add_argument("--no-repeat-ngram-size", type=int, default=3)
    p_gen.set_defaults(func=_cmd_generate)

    p_prof = sub.add_parser("profile-vram", help="Profile peak VRAM and throughput on CUDA")
    p_prof.add_argument("--config", required=True, help="Path to YAML config")
    p_prof.add_argument("--steps", type=int, default=3)
    p_prof.add_argument("--override", nargs="*", default=[], help="Dotted key=value overrides")
    p_prof.set_defaults(func=_cmd_profile_vram)

    p_dl = sub.add_parser("download-dataset", help="Download HF dataset locally into datasets/")
    p_dl.add_argument("--config", required=True, help="Path to YAML config")
    p_dl.add_argument("--override", nargs="*", default=[], help="Dotted key=value overrides")
    p_dl.set_defaults(func=_cmd_download_dataset)

    p_plot = sub.add_parser("plot-metrics", help="Render publication-grade JPG plots from metrics.jsonl")
    p_plot.add_argument("--run-dir", required=True, help="Run directory inside outputs/")
    p_plot.add_argument("--output-dir", default=None, help="Optional output plots directory")
    p_plot.set_defaults(func=_cmd_plot_metrics)

    p_sweep = sub.add_parser("eval-depths", help="Benchmark symmetric & asymmetric loop depths")
    p_sweep.add_argument("--config", required=True, help="Path to YAML config")
    p_sweep.add_argument("--checkpoint", required=True, help="Path to checkpoint .pt")
    p_sweep.add_argument("--loops", nargs="+", type=int, default=[1, 2, 4, 6, 8, 12, 16])
    p_sweep.add_argument("--max-batches", type=int, default=12)
    p_sweep.add_argument("--override", nargs="*", default=[], help="Dotted key=value overrides")
    p_sweep.set_defaults(func=_cmd_eval_depths)

    return parser


def main(argv: Optional[list[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
