"""Unified tokenizer wrappers (HuggingFace AutoTokenizer + zero-network AlgorithmicTokenizer)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

from looped_seq2seq.config import DataConfig, ModelConfig


class TokenizerWrapper(ABC):
    """Minimal common interface across HuggingFace and synthetic tokenizers."""

    @property
    @abstractmethod
    def vocab_size(self) -> int: ...

    @property
    @abstractmethod
    def pad_token_id(self) -> int: ...

    @property
    @abstractmethod
    def bos_token_id(self) -> int: ...

    @property
    @abstractmethod
    def eos_token_id(self) -> int: ...

    @abstractmethod
    def encode(self, text: str, max_length: int, add_eos: bool = True) -> list[int]: ...

    @abstractmethod
    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str: ...

    def batch_decode(
        self,
        batch_ids: Sequence[Sequence[int]],
        skip_special_tokens: bool = True,
    ) -> list[str]:
        return [self.decode(seq, skip_special_tokens=skip_special_tokens) for seq in batch_ids]


class HFTokenizerWrapper(TokenizerWrapper):
    """Wrapper around ``transformers.AutoTokenizer`` handling T5 BOS conventions cleanly."""

    def __init__(self, name_or_path: str, cache_dir: str = "datasets/.hf_cache") -> None:
        import os

        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        from transformers import AutoTokenizer

        self._tok = AutoTokenizer.from_pretrained(name_or_path, use_fast=True, cache_dir=cache_dir)
        if self._tok.pad_token_id is None:
            if self._tok.eos_token is not None:
                self._tok.pad_token = self._tok.eos_token
            else:
                self._tok.add_special_tokens({"pad_token": "<pad>"})
        self._pad_id = int(self._tok.pad_token_id)
        self._eos_id = int(
            self._tok.eos_token_id if self._tok.eos_token_id is not None else self._pad_id
        )
        # Allocate a dedicated non-pad BOS ID when the tokenizer has none (e.g. T5)
        # so decoder position 0 never hits the frozen zero padding embedding.
        if self._tok.bos_token_id is not None and int(self._tok.bos_token_id) != self._pad_id:
            self._bos_id = int(self._tok.bos_token_id)
        else:
            self._bos_id = int(len(self._tok))
        self._extra_ids = self._discover_sentinel_ids()

    def _discover_sentinel_ids(self) -> list[int]:
        ids: list[int] = []
        for idx in range(100):
            tok = f"<extra_id_{idx}>"
            tid = self._tok.convert_tokens_to_ids(tok)
            if isinstance(tid, int) and tid != self._tok.unk_token_id:
                ids.append(tid)
            else:
                break
        return ids

    @property
    def sentinel_ids(self) -> list[int]:
        return self._extra_ids

    @property
    def vocab_size(self) -> int:
        return int(len(self._tok))

    @property
    def pad_token_id(self) -> int:
        return self._pad_id

    @property
    def bos_token_id(self) -> int:
        return self._bos_id

    @property
    def eos_token_id(self) -> int:
        return self._eos_id

    def encode(self, text: str, max_length: int, add_eos: bool = True) -> list[int]:
        limit = max(1, max_length - (1 if add_eos else 0))
        ids = list(self._tok.encode(text, add_special_tokens=False, truncation=True, max_length=limit))
        if add_eos and (not ids or ids[-1] != self._eos_id):
            ids.append(self._eos_id)
        return ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        clean: list[int] = []
        raw_vocab_len = len(self._tok)
        for tid in ids:
            t = int(tid)
            if t == self._eos_id and skip_special_tokens:
                break
            if t == self._bos_id and (skip_special_tokens or t >= raw_vocab_len):
                continue
            if t >= raw_vocab_len:
                continue
            clean.append(t)
        return str(self._tok.decode(clean, skip_special_tokens=skip_special_tokens)).strip()


class AlgorithmicTokenizer(TokenizerWrapper):
    """Compact deterministic character tokenizer for synthetic latent-reasoning benchmarks."""

    SPECIALS = ("<pad>", "<bos>", "<eos>", "<unk>")
    SYMBOLS = tuple("0123456789+-*=|;, abcdefghijklmnopqrstuvwxyz")

    def __init__(self, target_vocab_size: int = 64) -> None:
        vocab: list[str] = list(self.SPECIALS) + list(self.SYMBOLS)
        while len(vocab) < target_vocab_size:
            vocab.append(f"<r{len(vocab)}>")
        self._id_to_tok = vocab
        self._tok_to_id = {tok: idx for idx, tok in enumerate(vocab)}
        self._pad_id = 0
        self._bos_id = 1
        self._eos_id = 2
        self._unk_id = 3

    @property
    def vocab_size(self) -> int:
        return len(self._id_to_tok)

    @property
    def pad_token_id(self) -> int:
        return self._pad_id

    @property
    def bos_token_id(self) -> int:
        return self._bos_id

    @property
    def eos_token_id(self) -> int:
        return self._eos_id

    def encode(self, text: str, max_length: int, add_eos: bool = True) -> list[int]:
        limit = max(1, max_length - (1 if add_eos else 0))
        ids = [self._tok_to_id.get(ch, self._unk_id) for ch in text[:limit]]
        if add_eos:
            ids.append(self._eos_id)
        return ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        chars: list[str] = []
        for raw_id in ids:
            tid = int(raw_id)
            if tid == self._eos_id and skip_special_tokens:
                break
            if skip_special_tokens and tid in (self._pad_id, self._bos_id, self._eos_id):
                continue
            if 0 <= tid < len(self._id_to_tok):
                chars.append(self._id_to_tok[tid])
        return "".join(chars).strip()


def build_tokenizer(data_cfg: DataConfig, model_cfg: ModelConfig) -> TokenizerWrapper:
    """Instantiate the appropriate tokenizer for the configured dataset type."""
    if data_cfg.dataset_type == "synthetic_reasoning":
        return AlgorithmicTokenizer(target_vocab_size=max(model_cfg.vocab_size, 64))
    return HFTokenizerWrapper(data_cfg.tokenizer_name, cache_dir=data_cfg.cache_dir)
