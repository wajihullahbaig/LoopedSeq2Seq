"""Streaming HF seq2seq datasets, T5 span corruption, and synthetic reasoning datasets."""

from __future__ import annotations

import logging
import os
import random
from pathlib import Path
from typing import Any, Iterator, Optional

import torch
from torch.utils.data import DataLoader, Dataset, IterableDataset

from looped_seq2seq.config import DataConfig, ModelConfig
from looped_seq2seq.data.collator import Seq2SeqCollator
from looped_seq2seq.data.tokenizer import HFTokenizerWrapper, TokenizerWrapper


def corrupt_spans(
    token_ids: list[int],
    sentinel_ids: list[int],
    eos_token_id: int,
    noise_density: float = 0.15,
    mean_span_length: float = 3.0,
    rng: Optional[random.Random] = None,
) -> tuple[list[int], list[int]]:
    """Apply T5-style contiguous span corruption to a token ID sequence.

    Returns ``(corrupted_src_ids, target_span_ids)``, both terminated by ``eos_token_id``.
    """
    if not token_ids:
        return [eos_token_id], [eos_token_id]
    if not sentinel_ids:
        raise ValueError("sentinel_ids must be non-empty for span corruption")

    gen = rng if rng is not None else random.Random()
    n_tok = len(token_ids)
    n_noise = max(1, min(n_tok, int(round(n_tok * noise_density))))
    n_spans = max(1, min(len(sentinel_ids), int(round(n_noise / max(mean_span_length, 1.0)))))

    # Sample `n_spans` non-overlapping span start positions randomly.
    possible_starts = list(range(n_tok))
    gen.shuffle(possible_starts)
    is_noise = [False] * n_tok
    remaining = n_noise
    span_count = 0
    for start in possible_starts:
        if remaining <= 0 or span_count >= n_spans:
            break
        if is_noise[start]:
            continue
        span_len = max(1, min(remaining, int(round(gen.expovariate(1.0 / max(mean_span_length, 1.0))))))
        placed = 0
        for pos in range(start, min(n_tok, start + span_len)):
            if is_noise[pos]:
                break
            is_noise[pos] = True
            placed += 1
        if placed > 0:
            remaining -= placed
            span_count += 1

    if not any(is_noise):
        is_noise[gen.randrange(n_tok)] = True

    src_out: list[int] = []
    tgt_out: list[int] = []
    sent_idx = 0
    idx = 0
    while idx < n_tok:
        if is_noise[idx]:
            sentinel = sentinel_ids[sent_idx % len(sentinel_ids)]
            sent_idx += 1
            src_out.append(sentinel)
            tgt_out.append(sentinel)
            while idx < n_tok and is_noise[idx]:
                tgt_out.append(token_ids[idx])
                idx += 1
        else:
            src_out.append(token_ids[idx])
            idx += 1

    src_out.append(eos_token_id)
    tgt_out.append(eos_token_id)
    return src_out, tgt_out


def download_hf_dataset(
    data_cfg: DataConfig,
    logger: Optional[logging.Logger] = None,
) -> Path:
    """Download a HuggingFace dataset and persist it as Arrow splits under ``datasets/``."""
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    from datasets import load_dataset, load_from_disk

    log = logger if logger is not None else logging.getLogger("looped_seq2seq.data")
    if data_cfg.local_dir:
        local_path = Path(data_cfg.local_dir)
    else:
        slug = data_cfg.dataset_name.replace("/", "_")
        if data_cfg.dataset_config:
            slug = f"{slug}_{data_cfg.dataset_config}"
        local_path = Path("datasets") / slug

    dict_meta = local_path / "dataset_dict.json"
    if dict_meta.exists():
        ds_existing = load_from_disk(str(local_path))
        split_summary = {name: len(ds_existing[name]) for name in ds_existing.keys()}
        log.info("Dataset already present at %s | splits=%s", local_path, split_summary)
        return local_path

    cache_path = Path(data_cfg.cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    log.info(
        "Downloading %s (%s) into %s (cache_dir=%s)...",
        data_cfg.dataset_name,
        data_cfg.dataset_config,
        local_path,
        cache_path,
    )
    ds = load_dataset(
        data_cfg.dataset_name,
        data_cfg.dataset_config,
        cache_dir=str(cache_path),
    )
    ds.save_to_disk(str(local_path))
    split_summary = {name: len(ds[name]) for name in ds.keys()}
    log.info("Saved dataset to %s | splits=%s", local_path, split_summary)
    return local_path


def _extract_seq2seq_pair(row: dict[str, Any], data_cfg: DataConfig) -> Optional[tuple[str, str]]:
    nested_key = data_cfg.nested_translation_key
    src_obj = row.get(nested_key) if nested_key and isinstance(row.get(nested_key), dict) else row
    src_text = src_obj.get(data_cfg.src_field)
    tgt_text = src_obj.get(data_cfg.tgt_field)
    if not isinstance(src_text, str) or not isinstance(tgt_text, str):
        return None
    src_text = src_text.strip()
    tgt_text = tgt_text.strip()
    if not src_text or not tgt_text:
        return None
    return src_text, tgt_text


class HFSeq2SeqMapDataset(Dataset):
    """Memory-mapped Arrow seq2seq dataset loaded from local ``datasets/`` directory."""

    def __init__(
        self,
        hf_split: Any,
        data_cfg: DataConfig,
        tokenizer: TokenizerWrapper,
    ) -> None:
        super().__init__()
        self.hf_split = hf_split
        self.data_cfg = data_cfg
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        return len(self.hf_split)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.hf_split[int(index)]
        pair = _extract_seq2seq_pair(row, self.data_cfg)
        if pair is None:
            # Rare blank row fallback: borrow next valid example deterministically.
            fallback_idx = (int(index) + 1) % len(self.hf_split)
            pair = _extract_seq2seq_pair(self.hf_split[fallback_idx], self.data_cfg)
        if pair is None:
            return {
                "src_ids": [self.tokenizer.eos_token_id],
                "tgt_ids": [self.tokenizer.eos_token_id],
                "src_text": "",
                "tgt_text": "",
            }
        src_text, tgt_text = pair
        src_ids = self.tokenizer.encode(src_text, max_length=self.data_cfg.max_src_len)
        tgt_ids = self.tokenizer.encode(tgt_text, max_length=self.data_cfg.max_tgt_len)
        return {
            "src_ids": src_ids,
            "tgt_ids": tgt_ids,
            "src_text": src_text,
            "tgt_text": tgt_text,
        }


class HFSeq2SeqIterableDataset(IterableDataset):
    """Streaming iterable dataset for any HuggingFace paired seq2seq corpus."""

    def __init__(
        self,
        data_cfg: DataConfig,
        tokenizer: TokenizerWrapper,
        split: str,
        repeat: bool = True,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.data_cfg = data_cfg
        self.tokenizer = tokenizer
        self.split = split
        self.repeat = repeat
        self.seed = seed

    def _extract_pair(self, row: dict[str, Any]) -> Optional[tuple[str, str]]:
        return _extract_seq2seq_pair(row, self.data_cfg)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        from datasets import load_dataset

        epoch = 0
        while True:
            ds = load_dataset(
                self.data_cfg.dataset_name,
                self.data_cfg.dataset_config,
                split=self.split,
                streaming=self.data_cfg.streaming,
                cache_dir=self.data_cfg.cache_dir,
            )
            if self.data_cfg.shuffle_buffer > 0 and self.repeat:
                ds = ds.shuffle(seed=self.seed + epoch, buffer_size=self.data_cfg.shuffle_buffer)
            for row in ds:
                pair = self._extract_pair(row)
                if pair is None:
                    continue
                src_text, tgt_text = pair
                src_ids = self.tokenizer.encode(src_text, max_length=self.data_cfg.max_src_len)
                tgt_ids = self.tokenizer.encode(tgt_text, max_length=self.data_cfg.max_tgt_len)
                if len(src_ids) < 2 or len(tgt_ids) < 2:
                    continue
                yield {"src_ids": src_ids, "tgt_ids": tgt_ids, "src_text": src_text, "tgt_text": tgt_text}
            if not self.repeat:
                break
            epoch += 1


class HFSpanCorruptionIterableDataset(IterableDataset):
    """Streaming T5-style denoising dataset on massive raw text corpora (e.g. C4)."""

    def __init__(
        self,
        data_cfg: DataConfig,
        tokenizer: TokenizerWrapper,
        split: str,
        repeat: bool = True,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.data_cfg = data_cfg
        self.tokenizer = tokenizer
        self.split = split
        self.repeat = repeat
        self.seed = seed
        if isinstance(tokenizer, HFTokenizerWrapper) and tokenizer.sentinel_ids:
            self.sentinel_ids = tokenizer.sentinel_ids
        else:
            # Reserve tail IDs if tokenizer does not expose <extra_id_k>.
            start = max(4, tokenizer.vocab_size - 64)
            self.sentinel_ids = list(range(start, tokenizer.vocab_size))

    def __iter__(self) -> Iterator[dict[str, Any]]:
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        from datasets import load_dataset

        rng = random.Random(self.seed)
        epoch = 0
        while True:
            ds = load_dataset(
                self.data_cfg.dataset_name,
                self.data_cfg.dataset_config,
                split=self.split,
                streaming=self.data_cfg.streaming,
                cache_dir=self.data_cfg.cache_dir,
            )
            if self.data_cfg.shuffle_buffer > 0 and self.repeat:
                ds = ds.shuffle(seed=self.seed + epoch, buffer_size=self.data_cfg.shuffle_buffer)
            for row in ds:
                text = row.get(self.data_cfg.text_field)
                if not isinstance(text, str):
                    continue
                text = text.strip()
                if len(text) < 20:
                    continue
                raw_ids = self.tokenizer.encode(
                    text, max_length=self.data_cfg.max_src_len, add_eos=False
                )
                if len(raw_ids) < 6:
                    continue
                src_ids, tgt_ids = corrupt_spans(
                    token_ids=raw_ids,
                    sentinel_ids=self.sentinel_ids,
                    eos_token_id=self.tokenizer.eos_token_id,
                    noise_density=self.data_cfg.span_noise_density,
                    mean_span_length=self.data_cfg.span_mean_length,
                    rng=rng,
                )
                src_ids = src_ids[: self.data_cfg.max_src_len]
                tgt_ids = tgt_ids[: self.data_cfg.max_tgt_len]
                yield {"src_ids": src_ids, "tgt_ids": tgt_ids}
            if not self.repeat:
                break
            epoch += 1


class SyntheticReasoningDataset(Dataset):
    """Deterministic seeded algorithmic seq2seq dataset testing latent multi-step reasoning."""

    def __init__(
        self,
        size: int,
        tokenizer: TokenizerWrapper,
        max_src_len: int = 64,
        max_tgt_len: int = 32,
        task: str = "chain_arith",
        steps: int = 5,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.size = int(size)
        self.tokenizer = tokenizer
        self.max_src_len = int(max_src_len)
        self.max_tgt_len = int(max_tgt_len)
        self.task = task
        self.steps = int(steps)
        self.seed = int(seed)

    def __len__(self) -> int:
        return self.size

    def _make_pair(self, index: int) -> tuple[str, str]:
        rng = random.Random(self.seed * 1_000_003 + index * 97 + 13)
        if self.task == "chain_arith":
            cur = rng.randint(0, 9)
            expr = [str(cur)]
            for _ in range(self.steps):
                op = rng.choice(("+", "-"))
                val = rng.randint(0, 9)
                expr.append(f"{op}{val}")
                cur = (cur + val) if op == "+" else (cur - val)
            return "".join(expr), str(cur)
        if self.task == "sort_reverse":
            seq = [rng.randint(0, 9) for _ in range(max(2, self.steps + 2))]
            src = "".join(str(d) for d in seq)
            tgt = "".join(str(d) for d in sorted(seq, reverse=True))
            return src, tgt
        raise ValueError(f"Unknown synthetic task: {self.task}")

    def __getitem__(self, index: int) -> dict[str, Any]:
        src_text, tgt_text = self._make_pair(index)
        src_ids = self.tokenizer.encode(src_text, max_length=self.max_src_len)
        tgt_ids = self.tokenizer.encode(tgt_text, max_length=self.max_tgt_len)
        return {
            "src_ids": src_ids,
            "tgt_ids": tgt_ids,
            "src_text": src_text,
            "tgt_text": tgt_text,
        }


def build_dataloaders(
    data_cfg: DataConfig,
    model_cfg: ModelConfig,
    tokenizer: TokenizerWrapper,
    batch_size: int,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader]:
    """Build train and validation ``DataLoader``s according to ``DataConfig``."""
    collator = Seq2SeqCollator(
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_to_multiple_of=data_cfg.pad_to_multiple_of,
    )
    if data_cfg.dataset_type == "synthetic_reasoning":
        train_ds: Dataset | IterableDataset = SyntheticReasoningDataset(
            size=data_cfg.synthetic_train_size,
            tokenizer=tokenizer,
            max_src_len=data_cfg.max_src_len,
            max_tgt_len=data_cfg.max_tgt_len,
            task=data_cfg.synthetic_task,
            steps=data_cfg.synthetic_steps,
            seed=seed,
        )
        val_ds: Dataset | IterableDataset = SyntheticReasoningDataset(
            size=data_cfg.synthetic_val_size,
            tokenizer=tokenizer,
            max_src_len=data_cfg.max_src_len,
            max_tgt_len=data_cfg.max_tgt_len,
            task=data_cfg.synthetic_task,
            steps=data_cfg.synthetic_steps,
            seed=seed + 10_000,
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=collator,
            num_workers=data_cfg.num_workers,
            pin_memory=True,
            drop_last=True,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collator,
            num_workers=data_cfg.num_workers,
            pin_memory=True,
            drop_last=False,
        )
        return train_loader, val_loader

    if data_cfg.dataset_type == "hf_seq2seq" and not data_cfg.streaming:
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        from datasets import load_dataset, load_from_disk

        if data_cfg.local_dir:
            local_path = download_hf_dataset(data_cfg)
            ds_dict = load_from_disk(str(local_path))
            tr_split = ds_dict[data_cfg.train_split]
            va_split = ds_dict[data_cfg.val_split]
        else:
            tr_split = load_dataset(
                data_cfg.dataset_name,
                data_cfg.dataset_config,
                split=data_cfg.train_split,
                cache_dir=data_cfg.cache_dir,
            )
            va_split = load_dataset(
                data_cfg.dataset_name,
                data_cfg.dataset_config,
                split=data_cfg.val_split,
                cache_dir=data_cfg.cache_dir,
            )
        train_map = HFSeq2SeqMapDataset(tr_split, data_cfg=data_cfg, tokenizer=tokenizer)
        val_map = HFSeq2SeqMapDataset(va_split, data_cfg=data_cfg, tokenizer=tokenizer)
        gen = torch.Generator().manual_seed(seed)
        train_loader = DataLoader(
            train_map,
            batch_size=batch_size,
            shuffle=True,
            generator=gen,
            collate_fn=collator,
            num_workers=data_cfg.num_workers,
            pin_memory=True,
            drop_last=True,
        )
        val_loader = DataLoader(
            val_map,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collator,
            num_workers=data_cfg.num_workers,
            pin_memory=True,
            drop_last=False,
        )
        return train_loader, val_loader

    if data_cfg.dataset_type == "hf_seq2seq":
        train_ds = HFSeq2SeqIterableDataset(
            data_cfg=data_cfg,
            tokenizer=tokenizer,
            split=data_cfg.train_split,
            repeat=True,
            seed=seed,
        )
        val_ds = HFSeq2SeqIterableDataset(
            data_cfg=data_cfg,
            tokenizer=tokenizer,
            split=data_cfg.val_split,
            repeat=False,
            seed=seed + 10_000,
        )
    else:
        train_ds = HFSpanCorruptionIterableDataset(
            data_cfg=data_cfg,
            tokenizer=tokenizer,
            split=data_cfg.train_split,
            repeat=True,
            seed=seed,
        )
        val_ds = HFSpanCorruptionIterableDataset(
            data_cfg=data_cfg,
            tokenizer=tokenizer,
            split=data_cfg.val_split,
            repeat=False,
            seed=seed + 10_000,
        )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        collate_fn=collator,
        num_workers=data_cfg.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        collate_fn=collator,
        num_workers=data_cfg.num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader
