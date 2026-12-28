"""Dynamic multiple-of-8 padding collator for FP16 Tensor Core efficiency."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import torch
from torch import Tensor


@dataclass
class Seq2SeqBatch:
    """Collated encoder-decoder training batch."""

    src_ids: Tensor
    src_mask: Tensor
    decoder_input_ids: Tensor
    tgt_mask: Tensor
    labels: Tensor
    mlm_labels: Optional[Tensor] = None

    def to(self, device: torch.device, non_blocking: bool = True) -> "Seq2SeqBatch":
        return Seq2SeqBatch(
            src_ids=self.src_ids.to(device, non_blocking=non_blocking),
            src_mask=self.src_mask.to(device, non_blocking=non_blocking),
            decoder_input_ids=self.decoder_input_ids.to(device, non_blocking=non_blocking),
            tgt_mask=self.tgt_mask.to(device, non_blocking=non_blocking),
            labels=self.labels.to(device, non_blocking=non_blocking),
            mlm_labels=(
                self.mlm_labels.to(device, non_blocking=non_blocking)
                if self.mlm_labels is not None
                else None
            ),
        )

    @property
    def num_src_tokens(self) -> int:
        return int(self.src_mask.sum().item())

    @property
    def num_tgt_tokens(self) -> int:
        return int((self.labels != -100).sum().item())


def _round_up(length: int, multiple: int) -> int:
    if multiple <= 1:
        return length
    return ((length + multiple - 1) // multiple) * multiple


class Seq2SeqCollator:
    """Pad variable-length seq2seq examples dynamically to Tensor-Core-friendly multiples."""

    def __init__(
        self,
        pad_token_id: int,
        bos_token_id: int,
        eos_token_id: int,
        pad_to_multiple_of: int = 8,
    ) -> None:
        self.pad_token_id = int(pad_token_id)
        self.bos_token_id = int(bos_token_id)
        self.eos_token_id = int(eos_token_id)
        self.pad_to_multiple_of = int(pad_to_multiple_of)

    def __call__(self, features: list[dict[str, Any]]) -> Seq2SeqBatch:
        if not features:
            raise ValueError("Cannot collate an empty batch")
        batch_size = len(features)

        raw_src = [f["src_ids"] for f in features]
        raw_tgt = [f["tgt_ids"] for f in features]

        max_src = _round_up(max(len(s) for s in raw_src), self.pad_to_multiple_of)
        max_tgt = _round_up(max(len(t) for t in raw_tgt), self.pad_to_multiple_of)

        src_ids = torch.full((batch_size, max_src), self.pad_token_id, dtype=torch.long)
        src_mask = torch.zeros((batch_size, max_src), dtype=torch.bool)
        dec_in = torch.full((batch_size, max_tgt), self.pad_token_id, dtype=torch.long)
        tgt_mask = torch.zeros((batch_size, max_tgt), dtype=torch.bool)
        labels = torch.full((batch_size, max_tgt), -100, dtype=torch.long)
        has_mlm = any(f.get("mlm_labels") is not None for f in features)
        mlm_labels = (
            torch.full((batch_size, max_src), -100, dtype=torch.long) if has_mlm else None
        )

        for i, (feat, s, t) in enumerate(zip(features, raw_src, raw_tgt)):
            s_len = len(s)
            if s_len > 0:
                src_ids[i, :s_len] = torch.tensor(s, dtype=torch.long)
                src_mask[i, :s_len] = True
            if mlm_labels is not None and feat.get("mlm_labels") is not None:
                m_seq = feat["mlm_labels"][:max_src]
                if m_seq:
                    mlm_labels[i, : len(m_seq)] = torch.tensor(m_seq, dtype=torch.long)
            t_len = len(t)
            if t_len > 0:
                t_tensor = torch.tensor(t, dtype=torch.long)
                labels[i, :t_len] = t_tensor
                # Teacher-forced decoder input: [BOS, y_0, y_1, ..., y_{L-2}]
                dec_in[i, 0] = self.bos_token_id
                if t_len > 1:
                    dec_in[i, 1:t_len] = t_tensor[:-1]
                tgt_mask[i, :t_len] = True
        return Seq2SeqBatch(
            src_ids=src_ids,
            src_mask=src_mask,
            decoder_input_ids=dec_in,
            tgt_mask=tgt_mask,
            labels=labels,
            mlm_labels=mlm_labels,
        )
