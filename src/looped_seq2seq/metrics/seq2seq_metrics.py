"""Pure-PyTorch/Python Seq2Seq metrics: token accuracy, perplexity, EM, BLEU-4, ROUGE-L."""

from __future__ import annotations

import math
from collections import Counter
from typing import Sequence

import torch
from torch import Tensor


def safe_perplexity(loss_val: float, max_exp: float = 20.0) -> float:
    """Exponentiate loss safely without overflowing to ``inf`` early in training."""
    if not math.isfinite(loss_val):
        return float("nan")
    return math.exp(min(max(loss_val, -max_exp), max_exp))


def compute_token_accuracy(logits: Tensor, labels: Tensor, ignore_index: int = -100) -> float:
    """Compute teacher-forced token accuracy ignoring masked positions."""
    preds = logits.detach().argmax(dim=-1)
    valid = labels != ignore_index
    total = int(valid.sum().item())
    if total == 0:
        return 0.0
    correct = int((preds[valid] == labels[valid]).sum().item())
    return float(correct) / float(total)


def compute_exact_match(preds: Sequence[str], refs: Sequence[str]) -> float:
    """Exact string match (trimmed) averaged across examples."""
    if not preds or len(preds) != len(refs):
        return 0.0
    matches = sum(1 for p, r in zip(preds, refs) if p.strip() == r.strip())
    return float(matches) / float(len(preds))


def _ngrams(tokens: list[str], n: int) -> Counter[tuple[str, ...]]:
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def compute_corpus_bleu(preds: Sequence[str], refs: Sequence[str], max_n: int = 4) -> float:
    """Compute corpus BLEU-N (0..100) with brevity penalty and Method-1 smoothing."""
    if not preds or len(preds) != len(refs):
        return 0.0
    clipped_counts = [0] * max_n
    total_counts = [0] * max_n
    pred_len = 0
    ref_len = 0

    for pred_str, ref_str in zip(preds, refs):
        pred_toks = pred_str.strip().split()
        ref_toks = ref_str.strip().split()
        pred_len += len(pred_toks)
        ref_len += len(ref_toks)
        for n in range(1, max_n + 1):
            p_ng = _ngrams(pred_toks, n)
            r_ng = _ngrams(ref_toks, n)
            total_counts[n - 1] += sum(p_ng.values())
            clipped_counts[n - 1] += sum(min(cnt, r_ng[ng]) for ng, cnt in p_ng.items())

    if pred_len == 0:
        return 0.0

    bp = 1.0 if pred_len > ref_len else math.exp(1.0 - float(ref_len) / float(pred_len))
    log_prec_sum = 0.0
    active_n = 0
    for n in range(max_n):
        denom = total_counts[n]
        if denom == 0:
            # Skip higher n-grams when all candidates are shorter than n.
            if n == 0:
                return 0.0
            continue
        numer = clipped_counts[n]
        prec = (float(numer) / float(denom)) if numer > 0 else (1.0 / (float(denom) * (2.0 ** (n + 1))))
        log_prec_sum += math.log(prec)
        active_n += 1

    if active_n == 0:
        return 0.0
    return 100.0 * bp * math.exp(log_prec_sum / float(active_n))


def _lcs_length(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    # Space-efficient DP: O(min(|a|, |b|)) memory.
    if len(b) > len(a):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for tok_a in a:
        curr = [0] * (len(b) + 1)
        for j, tok_b in enumerate(b, start=1):
            if tok_a == tok_b:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
        prev = curr
    return prev[-1]


def compute_rouge_l(preds: Sequence[str], refs: Sequence[str]) -> float:
    """Compute mean token-level ROUGE-L F1 score (0..100)."""
    if not preds or len(preds) != len(refs):
        return 0.0
    total_f1 = 0.0
    for pred_str, ref_str in zip(preds, refs):
        p_toks = pred_str.strip().split()
        r_toks = ref_str.strip().split()
        if not p_toks and not r_toks:
            total_f1 += 1.0
            continue
        if not p_toks or not r_toks:
            continue
        lcs = _lcs_length(p_toks, r_toks)
        if lcs == 0:
            continue
        prec = float(lcs) / float(len(p_toks))
        rec = float(lcs) / float(len(r_toks))
        total_f1 += 2.0 * prec * rec / (prec + rec)
    return 100.0 * total_f1 / float(len(preds))
