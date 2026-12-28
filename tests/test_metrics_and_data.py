"""Tests for metrics, sample logging tracker, datasets, span corruption, and collation."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import pytest
import torch

from looped_seq2seq.data.collator import Seq2SeqCollator
from looped_seq2seq.data.datasets import SyntheticReasoningDataset, corrupt_spans
from looped_seq2seq.data.tokenizer import AlgorithmicTokenizer
from looped_seq2seq.metrics.seq2seq_metrics import (
    compute_corpus_bleu,
    compute_exact_match,
    compute_rouge_l,
    compute_token_accuracy,
    safe_perplexity,
)
from looped_seq2seq.metrics.tracker import MetricsTracker


def test_seq2seq_metrics() -> None:
    assert math.isfinite(safe_perplexity(1000.0))
    assert math.isnan(safe_perplexity(float("nan")))
    assert compute_exact_match(["12", " 4 "], ["12", "4"]) == pytest.approx(1.0)
    assert compute_exact_match(["12", "5"], ["12", "4"]) == pytest.approx(0.5)

    assert compute_corpus_bleu(["the cat sat on the mat"], ["the cat sat on the mat"]) == pytest.approx(
        100.0, abs=1e-4
    )
    assert compute_corpus_bleu([""], ["the cat"]) == 0.0
    partial = compute_corpus_bleu(["the cat sat on mat"], ["the cat sat on the mat"])
    assert 0.0 < partial < 100.0

    assert compute_rouge_l(["a b c d"], ["a b c d"]) == pytest.approx(100.0)
    assert compute_rouge_l(["a x c d"], ["a b c d"]) == pytest.approx(75.0)

    logits = torch.tensor([[[0.0, 5.0, 1.0], [5.0, 0.0, 1.0]]])
    labels = torch.tensor([[1, -100]])
    assert compute_token_accuracy(logits, labels) == pytest.approx(1.0)


def test_metrics_tracker_writes_tb_jsonl_and_samples(tmp_path: Path) -> None:
    tracker = MetricsTracker(output_dir=tmp_path, enable_tensorboard=True, enable_wandb=False)
    tracker.log(1, {"train/loss": 2.5, "fp16/grad_scale": 16384.0})
    tracker.log_samples(
        1,
        "train",
        [{"src": "1+2+3", "ref": "6", "pred": "6", "enc_loops": 3, "dec_loops": 3, "exact_match": 1}],
    )
    tracker.log_samples(
        1,
        "eval",
        [{"src": "5-2", "ref": "3", "pred": "3", "enc_loops": 4, "dec_loops": 4, "exact_match": 1}],
    )
    tracker.close()

    assert (tmp_path / "metrics.jsonl").exists()
    assert (tmp_path / "train.log").exists()
    assert (tmp_path / "samples_train.jsonl").exists()
    assert (tmp_path / "samples_eval.jsonl").exists()
    assert len(list((tmp_path / "tb").glob("events.out.tfevents.*"))) >= 1

    rec = json.loads((tmp_path / "metrics.jsonl").read_text(encoding="utf-8").strip())
    assert rec["train/loss"] == pytest.approx(2.5)
    s_rec = json.loads((tmp_path / "samples_train.jsonl").read_text(encoding="utf-8").strip())
    assert s_rec["src"] == "1+2+3" and s_rec["pred"] == "6"


def test_synthetic_reasoning_and_span_corruption() -> None:
    tok = AlgorithmicTokenizer(64)
    ds_arith = SyntheticReasoningDataset(
        size=16, tokenizer=tok, task="chain_arith", steps=4, seed=123
    )
    item0 = ds_arith[0]
    assert item0["tgt_text"] == str(eval(item0["src_text"]))  # safe: generated digits + '+/-'
    assert ds_arith[0]["src_text"] == item0["src_text"]  # deterministic

    ds_sort = SyntheticReasoningDataset(
        size=8, tokenizer=tok, task="sort_reverse", steps=4, seed=7
    )
    s_item = ds_sort[0]
    assert s_item["tgt_text"] == "".join(sorted(s_item["src_text"], reverse=True))

    tokens = list(range(10, 40))
    sentinels = list(range(100, 120))
    eos = 1
    src, tgt = corrupt_spans(tokens, sentinels, eos_token_id=eos, rng=random.Random(0))
    assert src[-1] == eos and tgt[-1] == eos
    # Reconstruct original token stream from corrupted src + target spans.
    span_map: dict[int, list[int]] = {}
    cur_sent = None
    for tid in tgt[:-1]:
        if tid in sentinels:
            cur_sent = tid
            span_map[cur_sent] = []
        else:
            assert cur_sent is not None
            span_map[cur_sent].append(tid)
    rebuilt: list[int] = []
    for tid in src[:-1]:
        if tid in span_map:
            rebuilt.extend(span_map[tid])
        else:
            rebuilt.append(tid)
    assert rebuilt == tokens


def test_collator_multiple_of_8_and_masking() -> None:
    collator = Seq2SeqCollator(pad_token_id=0, bos_token_id=1, eos_token_id=2, pad_to_multiple_of=8)
    batch = collator(
        [
            {"src_ids": [5, 6, 7, 2], "tgt_ids": [8, 9, 2]},
            {"src_ids": [5, 6, 7, 8, 9, 10, 2], "tgt_ids": [8, 9, 10, 11, 2]},
        ]
    )
    assert batch.src_ids.shape == (2, 8)
    assert batch.decoder_input_ids.shape == (2, 8)
    assert batch.labels.shape == (2, 8)
    assert int(batch.decoder_input_ids[0, 0].item()) == 1  # BOS
    assert int(batch.decoder_input_ids[0, 1].item()) == 8
    assert int(batch.labels[0, 0].item()) == 8
    assert int(batch.labels[0, 3].item()) == -100
