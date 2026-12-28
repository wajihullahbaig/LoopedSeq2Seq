"""Streaming HF seq2seq datasets, T5 span corruption, and synthetic reasoning datasets."""

from __future__ import annotations

import logging
import os
import random
import re
from pathlib import Path
from typing import Any, Iterator, Optional

import torch
from torch.utils.data import DataLoader, Dataset, IterableDataset

from looped_seq2seq.config import DataConfig, DataSourceSpec, MLMConfig, ModelConfig
from looped_seq2seq.data.collator import Seq2SeqCollator
from looped_seq2seq.data.tokenizer import (
    HFTokenizerWrapper,
    LocalBPETokenizer,
    TokenizerWrapper,
    train_bpe_tokenizer_from_texts,
)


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


def ensure_local_bpe_tokenizer(
    data_cfg: DataConfig,
    vocab_size: int = 32128,
    samples_per_source: int = 60000,
    logger: Optional[logging.Logger] = None,
) -> Path:
    """Ensure a local ByteLevel BPE JSON tokenizer exists, training it from local NLP datasets if needed."""
    log = logger if logger is not None else logging.getLogger("looped_seq2seq.data")
    out_path = Path(data_cfg.tokenizer_name)
    if out_path.exists():
        log.info("Local BPE tokenizer already present at %s", out_path)
        return out_path

    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    from datasets import load_from_disk

    def _iter_corpus_texts() -> Iterator[str]:
        if data_cfg.dataset_type == "multi_seq2seq":
            for spec in data_cfg.sources:
                if spec.task_prefix:
                    yield spec.task_prefix.strip()
                local_path = Path(spec.local_dir) if spec.local_dir else (Path("datasets") / spec.name)
                if not (local_path / "dataset_dict.json").exists():
                    continue
                ds_dict = load_from_disk(str(local_path))
                split = ds_dict[spec.train_split]
                emitted = 0
                for idx in range(len(split)):
                    if emitted >= samples_per_source:
                        break
                    row = split[idx]
                    if spec.task_mode == "text_completion":
                        text = row.get(spec.src_field)
                        if not isinstance(text, str):
                            continue
                        cleaned = text.strip()
                        if (
                            not cleaned
                            or (cleaned.startswith("=") and cleaned.endswith("="))
                            or len(cleaned.split()) < 12
                        ):
                            continue
                        yield cleaned
                        emitted += 1
                    else:
                        sub_cfg = DataConfig(
                            src_field=spec.src_field,
                            tgt_field=spec.tgt_field,
                            nested_translation_key=spec.nested_translation_key,
                        )
                        pair = _extract_seq2seq_pair(row, sub_cfg)
                        if pair is None:
                            continue
                        yield pair[0]
                        yield pair[1]
                        emitted += 1
        elif data_cfg.local_dir and (Path(data_cfg.local_dir) / "dataset_dict.json").exists():
            ds_dict = load_from_disk(str(data_cfg.local_dir))
            split = ds_dict[data_cfg.train_split]
            emitted = 0
            for idx in range(len(split)):
                if emitted >= samples_per_source:
                    break
                row = split[idx]
                pair = _extract_seq2seq_pair(row, data_cfg)
                if pair is None:
                    continue
                yield pair[0]
                yield pair[1]
                emitted += 1

    log.info(
        "Training ByteLevel BPE tokenizer (vocab_size=%d, samples_per_source=%d) -> %s",
        vocab_size,
        samples_per_source,
        out_path,
    )
    trained_path = train_bpe_tokenizer_from_texts(
        _iter_corpus_texts(),
        output_path=out_path,
        vocab_size=vocab_size,
    )
    tok = LocalBPETokenizer(trained_path)
    probes = [
        ("en", "Translate this sentence cleanly into natural prose."),
        ("ur", "آج موسم بہت خوشگوار ہے۔"),
        ("ar", "الطقس جميل جداً اليوم في المدينة."),
        ("de", "Guten Morgen, wie geht es dir heute?"),
    ]
    for lang, sample in probes:
        ids = tok.encode(sample, max_length=128, add_eos=False)
        unks = sum(1 for tid in ids if tid == tok.unk_token_id)
        decoded = tok.decode(ids, skip_special_tokens=True)
        log.info(
            "Tokenizer probe [%s]: len=%d unks=%d roundtrip_ok=%s",
            lang,
            len(ids),
            unks,
            decoded == sample,
        )
    log.info("Tokenizer special <mask> id=%d (expected 4)", tok.mask_token_id)
    return trained_path


def download_all_datasets(
    data_cfg: DataConfig,
    logger: Optional[logging.Logger] = None,
    vocab_size: int = 32128,
) -> list[Path]:
    """Download single or all multi-task HuggingFace datasets locally into ``datasets/``."""
    if data_cfg.dataset_type == "multi_seq2seq":
        paths: list[Path] = []
        for spec in data_cfg.sources:
            sub_cfg = DataConfig(
                dataset_type="hf_seq2seq",
                dataset_name=spec.dataset_name,
                dataset_config=spec.dataset_config,
                train_split=spec.train_split,
                val_split=spec.val_split,
                src_field=spec.src_field,
                tgt_field=spec.tgt_field,
                nested_translation_key=spec.nested_translation_key,
                task_mode=spec.task_mode,
                streaming=False,
                cache_dir=data_cfg.cache_dir,
                local_dir=spec.local_dir or str(Path("datasets") / spec.name),
            )
            paths.append(download_hf_dataset(sub_cfg, logger=logger))
        if data_cfg.tokenizer_name.endswith(".json"):
            ensure_local_bpe_tokenizer(data_cfg, vocab_size=vocab_size, logger=logger)
        return paths
    paths = [download_hf_dataset(data_cfg, logger=logger)]
    if data_cfg.tokenizer_name.endswith(".json"):
        ensure_local_bpe_tokenizer(data_cfg, vocab_size=vocab_size, logger=logger)
    return paths


_RELIGIOUS_UR_EN_RE = re.compile(
    r"\b(allah|pharaoh|quran|qur'an|moses|jinn|paradise|hellfire|chastisement|believers|prodigals|messenger|apostle|verse|surah|sura|muhammad\s*\(?saw\)?|lord!|our lord|o prophet|resurrection|recompense|polytheists|unbelievers|disbelieved|righteous|hypocrites)\b",
    re.IGNORECASE,
)


def _extract_seq2seq_pair(
    row: dict[str, Any],
    data_cfg: DataConfig,
    exclude_religious_ur: bool = False,
) -> Optional[tuple[str, str]]:
    nested_key = data_cfg.nested_translation_key
    src_obj = row.get(nested_key) if nested_key and isinstance(row.get(nested_key), dict) else row
    src_text = src_obj.get(data_cfg.src_field)
    tgt_text = src_obj.get(data_cfg.tgt_field)
    if not isinstance(src_text, str) or not isinstance(tgt_text, str):
        return None
    src_text = src_text.replace("\r\n", "\n").strip()
    tgt_text = tgt_text.replace("\r\n", "\n").strip()
    if not src_text or not tgt_text:
        return None
    # Filter identical untranslated copies (e.g. "paper size" -> "paper size").
    if len(src_text) >= 4 and src_text.lower() == tgt_text.lower():
        return None
    # Filter misaligned contact/date/ID pairs (e.g. mismatched phone numbers or timestamps).
    s_nums = re.findall(r"\d+", src_text)
    t_nums = re.findall(r"\d+", tgt_text)
    if (
        sum(len(x) for x in s_nums) >= 4
        and sum(len(x) for x in t_nums) >= 4
        and set(s_nums).isdisjoint(set(t_nums))
    ):
        return None
    # Filter extreme length-ratio mismatches on parallel translation corpora only
    # (summarization tasks legitimately have long inputs and much shorter summaries).
    if data_cfg.nested_translation_key is not None:
        min_len = min(len(src_text), len(tgt_text))
        if min_len >= 12 and (max(len(src_text), len(tgt_text)) / min_len) > 3.5:
            return None
    # Ensure Urdu/Arabic fields actually contain Arabic/Urdu script characters.
    if data_cfg.tgt_field in ("ur", "ar"):
        if sum(1 for c in tgt_text if "\u0600" <= c <= "\u06ff") < 2:
            return None
    if data_cfg.src_field in ("ur", "ar"):
        if sum(1 for c in src_text if "\u0600" <= c <= "\u06ff") < 2:
            return None
    if exclude_religious_ur and data_cfg.tgt_field == "ur":
        if _RELIGIOUS_UR_EN_RE.search(src_text):
            return None
    return src_text, tgt_text


def _clean_wikitext_punctuation(text: str) -> str:
    return (
        text.replace(" @-@ ", "-")
        .replace(" @,@ ", ",")
        .replace(" @.@ ", ".")
        .replace(" , ", ", ")
        .replace(" . ", ". ")
        .replace(" : ", ": ")
        .replace(" ; ", "; ")
        .replace(" ( ", " (")
        .replace(" ) ", ") ")
    )


def _extract_text_completion_pair(
    row: dict[str, Any],
    data_cfg: DataConfig,
    index: int,
) -> Optional[tuple[str, str]]:
    text = row.get(data_cfg.src_field)
    if not isinstance(text, str):
        return None
    cleaned = _clean_wikitext_punctuation(text.strip())
    if not cleaned:
        return None
    if cleaned.startswith("=") and cleaned.endswith("="):
        return None
    words = cleaned.split()
    if len(words) < 12:
        return None
    # Bound window to 44 words so src + tgt strictly fit inside max_src_len/max_tgt_len
    # without silent middle-word truncation.
    window = words[:44]
    ratio = random.Random(int(index) * 7919 + 31).uniform(0.40, 0.52)
    cut = max(6, min(len(window) - 6, int(round(len(window) * ratio))))
    return " ".join(window[:cut]), " ".join(window[cut:])


class MultilingualMLMDataset(Dataset):
    """YAML-driven BERT 80/10/10 Masked Language Modeling + seq2seq denoising wrapper.

    Reuses already-loaded ``HFSeq2SeqMapDataset`` sources (zero extra downloads) and
    produces both encoder-aligned ``mlm_labels`` and clean reconstruction targets.
    """

    def __init__(
        self,
        source_datasets: list[HFSeq2SeqMapDataset],
        mlm_cfg: MLMConfig,
        tokenizer: TokenizerWrapper,
        max_src_len: int,
        max_tgt_len: int,
        deterministic: bool = False,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if not source_datasets:
            raise ValueError("MultilingualMLMDataset requires at least one source dataset")
        self.source_datasets = source_datasets
        self.mlm_cfg = mlm_cfg
        self.tokenizer = tokenizer
        self.max_src_len = int(max_src_len)
        self.max_tgt_len = int(max_tgt_len)
        self.deterministic = bool(deterministic)
        self.seed = int(seed)
        self.prefix_ids = tokenizer.encode(mlm_cfg.task_prefix, max_length=16, add_eos=False)
        self.mask_id = int(tokenizer.mask_token_id)

    def __len__(self) -> int:
        return sum(len(ds) for ds in self.source_datasets)

    def __getitem__(self, index: int) -> dict[str, Any]:
        rng = random.Random(self.seed * 1_000_033 + int(index) * 269 + 7)
        if self.deterministic:
            src_idx = int(index) % len(self.source_datasets)
            item_idx = (int(index) // len(self.source_datasets)) % len(self.source_datasets[src_idx])
        else:
            src_idx = rng.randrange(len(self.source_datasets))
            item_idx = rng.randrange(len(self.source_datasets[src_idx]))

        ds = self.source_datasets[src_idx]
        raw_item = ds[item_idx]
        # Alternate between source & target so MLM covers EN, UR, AR, and DE equally.
        if (int(index) % 2 == 1) and str(raw_item.get("tgt_text", "")).strip():
            clean_text = str(raw_item["tgt_text"]).strip()
        else:
            raw_src = str(raw_item.get("src_text", "")).strip()
            if ds.task_prefix and raw_src.startswith(ds.task_prefix):
                clean_text = raw_src[len(ds.task_prefix) :].strip()
            else:
                clean_text = raw_src
        if not clean_text:
            clean_text = str(raw_item.get("tgt_text", "")).strip() or "hello"

        content_limit = max(2, self.max_src_len - len(self.prefix_ids) - 1)
        content_ids = self.tokenizer.encode(clean_text, max_length=content_limit, add_eos=False)
        masked_ids = list(content_ids)
        content_mlm_labels = [-100] * len(content_ids)

        min_rand_id = min(5, max(0, self.tokenizer.vocab_size - 1))
        max_rand_id = max(min_rand_id, self.tokenizer.vocab_size - 1)
        candidate_positions = [i for i, tid in enumerate(content_ids) if tid >= min_rand_id]
        if not candidate_positions:
            candidate_positions = list(range(len(content_ids)))

        masked_any = False
        for pos in candidate_positions:
            if rng.random() < self.mlm_cfg.mask_prob:
                masked_any = True
                content_mlm_labels[pos] = content_ids[pos]
                u = rng.random()
                if u < self.mlm_cfg.replace_mask_prob:
                    masked_ids[pos] = self.mask_id
                elif u < self.mlm_cfg.replace_mask_prob + self.mlm_cfg.replace_random_prob:
                    masked_ids[pos] = rng.randint(min_rand_id, max_rand_id)
                # else: keep original token unchanged (still supervised in mlm_labels)

        if not masked_any and candidate_positions:
            pos = candidate_positions[rng.randrange(len(candidate_positions))]
            content_mlm_labels[pos] = content_ids[pos]
            masked_ids[pos] = self.mask_id

        src_ids = self.prefix_ids + masked_ids + [self.tokenizer.eos_token_id]
        mlm_labels = ([-100] * len(self.prefix_ids)) + content_mlm_labels + [-100]
        tgt_limit = max(1, self.max_tgt_len - 1)
        tgt_ids = content_ids[:tgt_limit] + [self.tokenizer.eos_token_id]
        return {
            "src_ids": src_ids,
            "tgt_ids": tgt_ids,
            "mlm_labels": mlm_labels,
            "src_text": self.tokenizer.decode(src_ids, skip_special_tokens=True),
            "tgt_text": clean_text,
            "task": "mlm",
        }


class HFSeq2SeqMapDataset(Dataset):
    """Memory-mapped Arrow seq2seq dataset loaded from local ``datasets/`` directory."""

    def __init__(
        self,
        hf_split: Any,
        data_cfg: DataConfig,
        tokenizer: TokenizerWrapper,
        task_prefix: str = "",
        task_name: str = "",
        exclude_religious_ur: bool = False,
    ) -> None:
        super().__init__()
        self.hf_split = hf_split
        self.data_cfg = data_cfg
        self.tokenizer = tokenizer
        self.task_prefix = task_prefix
        self.task_name = task_name
        self.exclude_religious_ur = bool(exclude_religious_ur)

    def __len__(self) -> int:
        return len(self.hf_split)

    def __getitem__(self, index: int) -> dict[str, Any]:
        n_rows = len(self.hf_split)
        pair: Optional[tuple[str, str]] = None
        for offset in range(min(64, n_rows)):
            cand_idx = (int(index) + offset) % n_rows
            row = self.hf_split[cand_idx]
            if self.data_cfg.task_mode == "text_completion":
                pair = _extract_text_completion_pair(row, self.data_cfg, cand_idx)
            else:
                pair = _extract_seq2seq_pair(
                    row, self.data_cfg, exclude_religious_ur=self.exclude_religious_ur
                )
            if pair is not None:
                break
        if pair is None:
            return {
                "src_ids": [self.tokenizer.eos_token_id],
                "tgt_ids": [self.tokenizer.eos_token_id],
                "src_text": self.task_prefix,
                "tgt_text": "",
                "task": self.task_name,
            }
        src_text, tgt_text = pair
        full_src = f"{self.task_prefix}{src_text}" if self.task_prefix else src_text
        src_ids = self.tokenizer.encode(full_src, max_length=self.data_cfg.max_src_len)
        tgt_ids = self.tokenizer.encode(tgt_text, max_length=self.data_cfg.max_tgt_len)
        return {
            "src_ids": src_ids,
            "tgt_ids": tgt_ids,
            "src_text": full_src,
            "tgt_text": tgt_text,
            "task": self.task_name,
        }


class MultiTaskSeq2SeqDataset(Dataset):
    """Simultaneous weight-balanced (train) or round-robin (val) multi-dataset mixture."""

    def __init__(
        self,
        sources: list[tuple[str, HFSeq2SeqMapDataset, float]],
        length: int,
        balanced_round_robin: bool = False,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if not sources:
            raise ValueError("MultiTaskSeq2SeqDataset requires at least one source")
        self.sources = sources
        self.length = int(length)
        self.balanced_round_robin = balanced_round_robin
        self.seed = int(seed)
        total_w = sum(w for _, _, w in sources)
        cum = 0.0
        self._cdf: list[float] = []
        for _, _, w in sources:
            cum += w / total_w
            self._cdf.append(cum)
        self._cdf[-1] = 1.0

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> dict[str, Any]:
        if self.balanced_round_robin:
            src_idx = int(index) % len(self.sources)
            item_pos = int(index) // len(self.sources)
            _, ds, _ = self.sources[src_idx]
            return ds[item_pos % len(ds)]

        rng = random.Random(self.seed * 1_000_003 + int(index) * 131 + 17)
        u = rng.random()
        src_idx = 0
        for i, edge in enumerate(self._cdf):
            if u <= edge:
                src_idx = i
                break
        _, ds, _ = self.sources[src_idx]
        item_idx = rng.randrange(len(ds))
        return ds[item_idx]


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
    mlm_cfg: Optional[MLMConfig] = None,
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

    if data_cfg.dataset_type == "multi_seq2seq":
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        from datasets import load_from_disk

        local_paths = download_all_datasets(data_cfg)
        train_sources: list[tuple[str, HFSeq2SeqMapDataset, float]] = []
        val_sources: list[tuple[str, HFSeq2SeqMapDataset, float]] = []
        for spec, local_path in zip(data_cfg.sources, local_paths):
            ds_dict = load_from_disk(str(local_path))
            sub_cfg = DataConfig(
                dataset_type="hf_seq2seq",
                dataset_name=spec.dataset_name,
                dataset_config=spec.dataset_config,
                train_split=spec.train_split,
                val_split=spec.val_split,
                src_field=spec.src_field,
                tgt_field=spec.tgt_field,
                nested_translation_key=spec.nested_translation_key,
                task_mode=spec.task_mode,
                streaming=False,
                cache_dir=data_cfg.cache_dir,
                local_dir=str(local_path),
                max_src_len=data_cfg.max_src_len,
                max_tgt_len=data_cfg.max_tgt_len,
            )
            tr_ds = HFSeq2SeqMapDataset(
                ds_dict[spec.train_split],
                data_cfg=sub_cfg,
                tokenizer=tokenizer,
                task_prefix=spec.task_prefix,
                task_name=spec.name,
                exclude_religious_ur=spec.exclude_religious_ur,
            )
            va_ds = HFSeq2SeqMapDataset(
                ds_dict[spec.val_split],
                data_cfg=sub_cfg,
                tokenizer=tokenizer,
                task_prefix=spec.task_prefix,
                task_name=spec.name,
            )
            train_sources.append((spec.name, tr_ds, spec.weight))
            val_sources.append((spec.name, va_ds, spec.weight))

        if mlm_cfg is not None and mlm_cfg.enabled:
            tr_mlm = MultilingualMLMDataset(
                source_datasets=[ds for _, ds, _ in train_sources],
                mlm_cfg=mlm_cfg,
                tokenizer=tokenizer,
                max_src_len=data_cfg.max_src_len,
                max_tgt_len=data_cfg.max_tgt_len,
                deterministic=False,
                seed=seed + 5_000,
            )
            va_mlm = MultilingualMLMDataset(
                source_datasets=[ds for _, ds, _ in val_sources],
                mlm_cfg=mlm_cfg,
                tokenizer=tokenizer,
                max_src_len=data_cfg.max_src_len,
                max_tgt_len=data_cfg.max_tgt_len,
                deterministic=True,
                seed=seed + 15_000,
            )
            train_sources.append(("mlm", tr_mlm, mlm_cfg.task_weight))
            val_sources.append(("mlm", va_mlm, mlm_cfg.task_weight))

        train_mix = MultiTaskSeq2SeqDataset(
            train_sources,
            length=data_cfg.virtual_epoch_size,
            balanced_round_robin=False,
            seed=seed,
        )
        val_len = max(512, min(4000, sum(len(ds) for _, ds, _ in val_sources)))
        val_mix = MultiTaskSeq2SeqDataset(
            val_sources,
            length=val_len,
            balanced_round_robin=True,
            seed=seed + 10_000,
        )
        train_loader = DataLoader(
            train_mix,
            batch_size=batch_size,
            shuffle=False,  # Deterministic seeded weighting inside MultiTaskSeq2SeqDataset
            collate_fn=collator,
            num_workers=data_cfg.num_workers,
            pin_memory=True,
            drop_last=True,
        )
        val_loader = DataLoader(
            val_mix,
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
        train_final: Dataset = train_map
        val_final: Dataset = val_map
        if mlm_cfg is not None and mlm_cfg.enabled:
            tr_mlm = MultilingualMLMDataset(
                source_datasets=[train_map],
                mlm_cfg=mlm_cfg,
                tokenizer=tokenizer,
                max_src_len=data_cfg.max_src_len,
                max_tgt_len=data_cfg.max_tgt_len,
                deterministic=False,
                seed=seed + 5_000,
            )
            va_mlm = MultilingualMLMDataset(
                source_datasets=[val_map],
                mlm_cfg=mlm_cfg,
                tokenizer=tokenizer,
                max_src_len=data_cfg.max_src_len,
                max_tgt_len=data_cfg.max_tgt_len,
                deterministic=True,
                seed=seed + 15_000,
            )
            train_final = MultiTaskSeq2SeqDataset(
                [(data_cfg.dataset_name, train_map, 1.0), ("mlm", tr_mlm, mlm_cfg.task_weight)],
                length=len(train_map),
                balanced_round_robin=False,
                seed=seed,
            )
            val_final = MultiTaskSeq2SeqDataset(
                [(data_cfg.dataset_name, val_map, 1.0), ("mlm", va_mlm, mlm_cfg.task_weight)],
                length=len(val_map),
                balanced_round_robin=True,
                seed=seed + 10_000,
            )
        gen = torch.Generator().manual_seed(seed)
        train_loader = DataLoader(
            train_final,
            batch_size=batch_size,
            shuffle=(not (mlm_cfg is not None and mlm_cfg.enabled)),
            generator=gen,
            collate_fn=collator,
            num_workers=data_cfg.num_workers,
            pin_memory=True,
            drop_last=True,
        )
        val_loader = DataLoader(
            val_final,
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
