"""Evaluation metrics, JPEG plotting, and multi-sink telemetry tracker."""

from looped_seq2seq.metrics.plotter import (
    load_metrics_jsonl,
    plot_depth_sweep,
    plot_metrics_from_jsonl,
    plot_sample_showcase,
)
from looped_seq2seq.metrics.seq2seq_metrics import (
    compute_corpus_bleu,
    compute_exact_match,
    compute_rouge_l,
    compute_token_accuracy,
    safe_perplexity,
)
from looped_seq2seq.metrics.tracker import MetricsTracker, collect_gpu_stats

__all__ = [
    "MetricsTracker",
    "collect_gpu_stats",
    "compute_corpus_bleu",
    "compute_exact_match",
    "compute_rouge_l",
    "compute_token_accuracy",
    "load_metrics_jsonl",
    "plot_depth_sweep",
    "plot_metrics_from_jsonl",
    "plot_sample_showcase",
    "safe_perplexity",
]
