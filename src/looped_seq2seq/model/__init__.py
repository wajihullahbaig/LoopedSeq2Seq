"""Dual-looped Transformer Seq2Seq model package."""

from looped_seq2seq.model.looped_decoder import DecoderOutput, LoopedTransformerDecoder
from looped_seq2seq.model.looped_encoder import EncoderOutput, LoopedTransformerEncoder
from looped_seq2seq.model.norms import RMSNorm, soft_l2_update_clip
from looped_seq2seq.model.recurrence import (
    AdaptiveExitGate,
    CrossDepthMemoryRouter,
    InfiLoopResidual,
    InputInjectionAdapter,
    RecurrentDepthModulator,
    compute_contraction_loss,
    compute_exit_distribution,
    ouro_kl_to_uniform,
)
from looped_seq2seq.model.rope import RotaryEmbedding
from looped_seq2seq.model.seq2seq import LoopedSeq2SeqModel, Seq2SeqForwardOutput

__all__ = [
    "AdaptiveExitGate",
    "CrossDepthMemoryRouter",
    "DecoderOutput",
    "EncoderOutput",
    "InfiLoopResidual",
    "InputInjectionAdapter",
    "LoopedSeq2SeqModel",
    "LoopedTransformerDecoder",
    "LoopedTransformerEncoder",
    "RMSNorm",
    "RecurrentDepthModulator",
    "RotaryEmbedding",
    "Seq2SeqForwardOutput",
    "compute_contraction_loss",
    "compute_exit_distribution",
    "ouro_kl_to_uniform",
    "soft_l2_update_clip",
]
