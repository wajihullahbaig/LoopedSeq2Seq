"""Large-scale streaming/local/multi-task data pipeline, span corruption, & collation."""

from looped_seq2seq.data.collator import Seq2SeqBatch, Seq2SeqCollator
from looped_seq2seq.data.datasets import (
    HFSeq2SeqIterableDataset,
    HFSeq2SeqMapDataset,
    HFSpanCorruptionIterableDataset,
    MultiTaskSeq2SeqDataset,
    MultilingualMLMDataset,
    SyntheticReasoningDataset,
    build_dataloaders,
    corrupt_spans,
    download_all_datasets,
    download_hf_dataset,
    ensure_local_bpe_tokenizer,
)
from looped_seq2seq.data.tokenizer import (
    AlgorithmicTokenizer,
    HFTokenizerWrapper,
    LocalBPETokenizer,
    TokenizerWrapper,
    build_tokenizer,
    train_bpe_tokenizer_from_texts,
)

__all__ = [
    "AlgorithmicTokenizer",
    "HFSeq2SeqIterableDataset",
    "HFSeq2SeqMapDataset",
    "HFSpanCorruptionIterableDataset",
    "HFTokenizerWrapper",
    "LocalBPETokenizer",
    "MultiTaskSeq2SeqDataset",
    "MultilingualMLMDataset",
    "Seq2SeqBatch",
    "Seq2SeqCollator",
    "SyntheticReasoningDataset",
    "TokenizerWrapper",
    "build_dataloaders",
    "build_tokenizer",
    "corrupt_spans",
    "download_all_datasets",
    "download_hf_dataset",
    "ensure_local_bpe_tokenizer",
    "train_bpe_tokenizer_from_texts",
]
