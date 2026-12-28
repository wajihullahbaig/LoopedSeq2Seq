"""Tests for JPEG metric plotting and in-memory HFSeq2SeqMapDataset."""

from __future__ import annotations

import json
from pathlib import Path

from datasets import Dataset
from PIL import Image

from looped_seq2seq.config import DataConfig, ExperimentConfig
from looped_seq2seq.data.datasets import HFSeq2SeqMapDataset, MultiTaskSeq2SeqDataset
from looped_seq2seq.data.tokenizer import (
    AlgorithmicTokenizer,
    LocalBPETokenizer,
    train_bpe_tokenizer_from_texts,
)
from looped_seq2seq.metrics.plotter import (
    plot_depth_sweep,
    plot_metrics_from_jsonl,
    plot_sample_showcase,
)


def _write_metrics(path: Path, records: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")


def test_plot_metrics_rich_and_sparse(tmp_path: Path) -> None:
    rich_records = []
    for step in range(1, 81, 10):
        rec = {
            "step": step,
            "train/loss": 6.0 / (1.0 + 0.05 * step),
            "train/ce_loss": 5.8 / (1.0 + 0.05 * step),
            "train/ppl": 400.0 / (1.0 + 0.08 * step),
            "train/tok_acc": min(0.95, 0.1 + 0.008 * step),
            "train/lr": 3e-4 * (step / 80.0),
            "loss_by_loop/sup_0": 6.2 / (1.0 + 0.05 * step),
            "loss_by_loop/sup_1": 5.9 / (1.0 + 0.05 * step),
            "exit_gate/expected_depth": 3.0 + 0.01 * step,
            "exit_gate/entropy": 1.2 - 0.005 * step,
            "loop_delta/enc_last": 0.4 / (1.0 + 0.02 * step),
            "loop_delta/dec_last": 0.5 / (1.0 + 0.02 * step),
            "infiloop/enc_mean_gamma": 0.35,
            "infiloop/dec_mean_gamma": 0.32,
            "novelty/contraction_loss": 0.02 / (1.0 + 0.03 * step),
            "novelty/cross_router_w_surface": 0.12,
            "novelty/cross_router_w_mid": 0.22,
            "novelty/cross_router_w_deep": 0.66,
            "fp16/grad_scale": 16384.0,
            "fp16/overflow_steps_total": 0,
            "fp16/nan_loss_events": 0,
            "fp16/grad_norm_pre_clip": 2.5 / (1.0 + 0.02 * step),
            "fp16/grad_norm_post_clip": 1.0,
            "fp16/max_activation_abs": 12.0 + 0.05 * step,
            "gpu/mem_allocated_gb": 4.2,
            "gpu/mem_reserved_gb": 5.8,
            "gpu/mem_peak_gb": 8.1,
            "perf/tokens_per_sec": 9500.0 + step * 5.0,
            "perf/step_ms": 820.0,
            "tokens/seen_millions": 0.01 * step,
        }
        if step in (21, 51, 71):
            rec.update(
                {
                    "val/loss": 5.5 / (1.0 + 0.04 * step),
                    "val/ppl": 250.0 / (1.0 + 0.06 * step),
                    "val/tok_acc": 0.15 + 0.006 * step,
                    "val/bleu": 2.0 + 0.1 * step,
                    "val/rouge_l": 8.0 + 0.15 * step,
                    "val/exact_match": 0.02 + 0.001 * step,
                    "depth_scaling/T2_loss": 5.7 / (1.0 + 0.04 * step),
                    "depth_scaling/T6_loss": 5.4 / (1.0 + 0.04 * step),
                    "depth_scaling/T10_loss": 5.3 / (1.0 + 0.04 * step),
                }
            )
        rich_records.append(rec)

    rich_jsonl = tmp_path / "rich.jsonl"
    _write_metrics(rich_jsonl, rich_records)
    rich_paths = plot_metrics_from_jsonl(rich_jsonl, tmp_path / "plots_rich", title_prefix="TestRich")
    assert len(rich_paths) == 5
    for p in rich_paths:
        assert p.exists() and p.stat().st_size > 10_000
        with Image.open(p) as img:
            assert img.format == "JPEG"
            assert img.size[0] >= 1000

    # Sparse 1-step metrics must not crash.
    sparse_jsonl = tmp_path / "sparse.jsonl"
    _write_metrics(sparse_jsonl, [{"step": 1, "train/loss": 4.2}])
    sparse_paths = plot_metrics_from_jsonl(sparse_jsonl, tmp_path / "plots_sparse", title_prefix="Sparse")
    assert len(sparse_paths) == 5
    for p in sparse_paths:
        assert p.exists() and p.stat().st_size > 5_000


def test_hf_seq2seq_map_dataset_in_memory() -> None:
    raw = Dataset.from_dict(
        {
            "translation": [
                {"de": "hallo welt", "en": "hello world"},
                {"de": "", "en": ""},
                {"de": "guten tag", "en": "good day"},
            ]
        }
    )
    cfg = DataConfig(
        dataset_type="hf_seq2seq",
        src_field="de",
        tgt_field="en",
        nested_translation_key="translation",
        streaming=False,
        max_src_len=32,
        max_tgt_len=32,
    )
    tok = AlgorithmicTokenizer(64)
    ds = HFSeq2SeqMapDataset(raw, data_cfg=cfg, tokenizer=tok)
    assert len(ds) == 3
    item0 = ds[0]
    assert item0["src_text"] == "hallo welt"
    assert item0["tgt_text"] == "hello world"
    assert item0["src_ids"][-1] == tok.eos_token_id
    # Empty row falls back cleanly to next valid row.
    item1 = ds[1]
    assert item1["src_text"] == "guten tag"


def test_plot_depth_sweep(tmp_path: Path) -> None:
    sweep = {
        "checkpoint_step": 200,
        "train_loops_min": 2,
        "train_loops_max": 6,
        "symmetric": [
            {"enc_loops": 1, "dec_loops": 1, "loss": 5.8, "tok_acc": 0.21, "latency_ms": 40.0, "enc_rel_delta": 0.6, "dec_rel_delta": 0.55},
            {"enc_loops": 2, "dec_loops": 2, "loss": 5.4, "tok_acc": 0.24, "latency_ms": 62.0, "enc_rel_delta": 0.45, "dec_rel_delta": 0.42},
            {"enc_loops": 6, "dec_loops": 6, "loss": 5.1, "tok_acc": 0.27, "latency_ms": 140.0, "enc_rel_delta": 0.25, "dec_rel_delta": 0.28},
            {"enc_loops": 12, "dec_loops": 12, "loss": 5.15, "tok_acc": 0.265, "latency_ms": 265.0, "enc_rel_delta": 0.14, "dec_rel_delta": 0.16},
        ],
        "asymmetric": [
            {"enc_loops": 2, "dec_loops": 6, "loss": 5.25, "tok_acc": 0.25, "latency_ms": 100.0},
            {"enc_loops": 6, "dec_loops": 2, "loss": 5.32, "tok_acc": 0.245, "latency_ms": 95.0},
        ],
    }
    out_path = plot_depth_sweep(sweep, tmp_path / "plots", title_prefix="TestSweep")
    assert out_path.exists() and out_path.stat().st_size > 10_000
    with Image.open(out_path) as img:
        assert img.format == "JPEG"
        assert img.size[0] >= 1000


def test_plot_sample_showcase(tmp_path: Path) -> None:
    _write_metrics(
        tmp_path / "samples_eval.jsonl",
        [
            {"step": 100, "src": "Guten Morgen!", "ref": "Good morning!", "pred": "Good morning", "enc_loops": 6, "dec_loops": 6, "exact_match": 0},
            {"step": 100, "src": "Danke sehr.", "ref": "Thank you very much.", "pred": "Thank you.", "enc_loops": 6, "dec_loops": 6, "exact_match": 0},
        ],
    )
    _write_metrics(
        tmp_path / "samples_inference.jsonl",
        [
            {"step": 200, "src": "Wie geht es dir?", "pred": "How are you?", "enc_loops": 10, "dec_loops": 10, "latency_ms": 145.2},
        ],
    )
    out = plot_sample_showcase(tmp_path, tmp_path / "plots", title_prefix="ShowcaseTest")
    assert out.exists() and out.stat().st_size > 15_000
    with Image.open(out) as img:
        assert img.format == "JPEG"
        assert img.size[0] >= 1000


def test_multi_task_seq2seq_dataset_and_yaml() -> None:
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "multitask_16gb.yaml"
    exp = ExperimentConfig.from_yaml(cfg_path)
    assert exp.data.dataset_type == "multi_seq2seq"
    assert len(exp.data.sources) == 4
    source_names = {s.name for s in exp.data.sources}
    assert "gsm8k" not in source_names
    assert "opus_en_ur" in source_names
    assert "wikitext_completion" in source_names

    tok = AlgorithmicTokenizer(64)
    ds_a = HFSeq2SeqMapDataset(
        Dataset.from_dict({"de": ["hallo", "welt"], "en": ["hello", "world"]}),
        data_cfg=DataConfig(src_field="de", tgt_field="en", nested_translation_key=None, max_src_len=48, max_tgt_len=32),
        tokenizer=tok,
        task_prefix="de: ",
        task_name="de_en",
    )
    ds_b = HFSeq2SeqMapDataset(
        Dataset.from_dict({"text": ["= Header =", "  ", "one two three four five six seven eight nine ten eleven twelve thirteen fourteen"]}),
        data_cfg=DataConfig(src_field="text", tgt_field="text", nested_translation_key=None, task_mode="text_completion", max_src_len=64, max_tgt_len=64),
        tokenizer=tok,
        task_prefix="complete: ",
        task_name="wiki",
    )
    mix_rr = MultiTaskSeq2SeqDataset([("de_en", ds_a, 0.5), ("wiki", ds_b, 0.5)], length=4, balanced_round_robin=True)
    assert mix_rr[0]["src_text"].startswith("de: ")
    assert mix_rr[1]["src_text"].startswith("complete: ")
    assert "Header" not in mix_rr[1]["src_text"]
    assert mix_rr[1]["tgt_text"]
    mix_w = MultiTaskSeq2SeqDataset([("de_en", ds_a, 0.7), ("wiki", ds_b, 0.3)], length=20, balanced_round_robin=False, seed=7)
    tasks_seen = {mix_w[i]["task"] for i in range(20)}
    assert tasks_seen == {"de_en", "wiki"}


def test_local_bpe_tokenizer_urdu_multilingual_roundtrip(tmp_path: Path) -> None:
    corpus = [
        "translate English to Urdu: The weather is very pleasant today.",
        "آج موسم بہت خوشگوار ہے۔",
        "translate German to English: Guten Morgen, wie geht es dir heute?",
        "complete text: The quick brown fox jumps over the lazy dog in the park.",
    ] * 8
    tok_path = train_bpe_tokenizer_from_texts(
        corpus,
        output_path=tmp_path / "test_bpe.json",
        vocab_size=1024,
        min_frequency=1,
    )
    tok = LocalBPETokenizer(tok_path)
    assert (tok.pad_token_id, tok.bos_token_id, tok.eos_token_id, tok.unk_token_id) == (0, 1, 2, 3)
    for sample in (
        "The weather is very pleasant today.",
        "آج موسم بہت خوشگوار ہے۔",
        "Guten Morgen, wie geht es dir heute?",
    ):
        ids = tok.encode(sample, max_length=128, add_eos=False)
        assert all(tid != tok.unk_token_id for tid in ids)
        assert tok.decode(ids, skip_special_tokens=True) == sample
