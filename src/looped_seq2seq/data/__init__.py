"""Large-scale streaming/local data pipeline, span corruption, synthetic reasoning, & collation."""

from looped_seq2seq.data.collator import Seq2SeqBatch, Seq2SeqCollator
from looped_seq2seq.data.datasets import (
    HFSeq2SeqIterableDataset,
    HFSeq2SeqMapDataset,
    HFSpanCorruptionIterableDataset,
    SyntheticReasoningDataset,
    build_dataloaders,
    corrupt_spans,
    download_hf_dataset,
)
from looped_seq2seq.data.tokenizer import (
    AlgorithmicTokenizer,
    HFTokenizerWrapper,
    TokenizerWrapper,
    build_tokenizer,
)

__all__ = [
    "AlgorithmicTokenizer",
    "HFSeq2SeqIterableDataset",
    "HFSeq2SeqMapDataset",
    "HFSpanCorruptionIterableDataset",
    "HFTokenizerWrapper",
    "Seq2SeqBatch",
    "Seq2SeqCollator",
    "SyntheticReasoningDataset",
    "TokenizerWrapper",
    "build_dataloaders",
    "build_tokenizer",
    "corrupt_spans",
    "download_hf_dataset",
]
