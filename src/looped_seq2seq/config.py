"""Typed dataclass configuration system with YAML serialization and override support."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Literal, Optional, Type, TypeVar, get_args, get_origin, get_type_hints

import yaml

T = TypeVar("T")


@dataclass
class LoopConfig:
    """Configuration controlling recurrent depth inside an encoder or decoder."""

    num_core_layers: int = 2
    num_prelude_layers: int = 1
    num_coda_layers: int = 1
    train_loops_min: int = 2
    train_loops_max: int = 6
    eval_loops: int = 6
    bptt_steps: int = 4
    residual_mode: Literal["infiloop", "carry_last"] = "infiloop"
    use_input_injection: bool = True
    use_depth_modulator: bool = True
    update_clip_norm: float = 4.0
    use_exit_gate: bool = True
    exit_kl_weight: float = 0.05
    exit_threshold: float = 0.5
    gradient_checkpointing: bool = True

    def validate(self, role: str) -> None:
        if self.num_core_layers < 1:
            raise ValueError(f"{role}.num_core_layers must be >= 1, got {self.num_core_layers}")
        if self.num_prelude_layers < 0:
            raise ValueError(
                f"{role}.num_prelude_layers must be >= 0, got {self.num_prelude_layers}"
            )
        if self.num_coda_layers < 0:
            raise ValueError(f"{role}.num_coda_layers must be >= 0, got {self.num_coda_layers}")
        if self.train_loops_min < 1:
            raise ValueError(f"{role}.train_loops_min must be >= 1, got {self.train_loops_min}")
        if self.train_loops_max < self.train_loops_min:
            raise ValueError(
                f"{role}.train_loops_max ({self.train_loops_max}) must be >= "
                f"train_loops_min ({self.train_loops_min})"
            )
        if self.eval_loops < 1:
            raise ValueError(f"{role}.eval_loops must be >= 1, got {self.eval_loops}")
        if self.bptt_steps < 1:
            raise ValueError(f"{role}.bptt_steps must be >= 1, got {self.bptt_steps}")
        if self.residual_mode not in ("infiloop", "carry_last"):
            raise ValueError(f"{role}.residual_mode invalid: {self.residual_mode}")
        if self.update_clip_norm < 0.0:
            raise ValueError(f"{role}.update_clip_norm must be >= 0.0")
        if self.exit_kl_weight < 0.0:
            raise ValueError(f"{role}.exit_kl_weight must be >= 0.0")
        if not (0.0 < self.exit_threshold <= 1.0):
            raise ValueError(f"{role}.exit_threshold must be in (0, 1], got {self.exit_threshold}")


@dataclass
class ModelConfig:
    """Architecture configuration for the dual-looped Encoder-Decoder Transformer."""

    vocab_size: int = 32128
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2
    d_model: int = 512
    n_heads: int = 8
    n_kv_heads: Optional[int] = None
    d_ff: int = 1536
    dropout: float = 0.05
    max_seq_len: int = 512
    rope_theta: float = 10000.0
    use_qk_norm: bool = True
    tie_embeddings: bool = True
    logit_soft_cap: float = 30.0
    rms_norm_eps: float = 1e-6
    infiloop_init_beta: float = 0.85
    use_cross_memory_router: bool = True
    trajectory_contraction_weight: float = 0.01
    trajectory_contraction_alpha: float = 0.95
    use_loop_lora: bool = False
    loop_lora_rank: int = 16
    loop_lora_max_steps: int = 16
    encoder_loop: LoopConfig = field(default_factory=LoopConfig)
    decoder_loop: LoopConfig = field(default_factory=LoopConfig)

    def validate(self) -> None:
        if self.vocab_size < 4:
            raise ValueError(f"model.vocab_size must be >= 4, got {self.vocab_size}")
        if self.d_model < 1 or self.n_heads < 1:
            raise ValueError("model.d_model and model.n_heads must be positive")
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"model.d_model ({self.d_model}) must be divisible by model.n_heads ({self.n_heads})"
            )
        if self.n_kv_heads is not None:
            if self.n_kv_heads < 1 or self.n_kv_heads > self.n_heads:
                raise ValueError(
                    f"model.n_kv_heads ({self.n_kv_heads}) must be in [1, n_heads={self.n_heads}]"
                )
            if self.n_heads % self.n_kv_heads != 0:
                raise ValueError(
                    f"model.n_heads ({self.n_heads}) must be divisible by "
                    f"model.n_kv_heads ({self.n_kv_heads}) for GQA"
                )
        head_dim = self.d_model // self.n_heads
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim ({head_dim}) must be even for RoPE")
        if self.d_ff < 1:
            raise ValueError(f"model.d_ff must be >= 1, got {self.d_ff}")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"model.dropout must be in [0, 1), got {self.dropout}")
        if self.logit_soft_cap < 0.0:
            raise ValueError("model.logit_soft_cap must be >= 0.0")
        if self.trajectory_contraction_weight < 0.0:
            raise ValueError("model.trajectory_contraction_weight must be >= 0.0")
        if self.trajectory_contraction_alpha <= 0.0:
            raise ValueError("model.trajectory_contraction_alpha must be > 0.0")
        if self.loop_lora_rank < 1 or self.loop_lora_max_steps < 1:
            raise ValueError("model.loop_lora_rank and model.loop_lora_max_steps must be >= 1")
        self.encoder_loop.validate("model.encoder_loop")
        self.decoder_loop.validate("model.decoder_loop")


@dataclass
class PrecisionConfig:
    """Mixed-precision and FP16 numerical safety configuration."""

    dtype: Literal["fp16", "bf16", "fp32"] = "fp16"
    init_scale: float = 16384.0
    growth_factor: float = 2.0
    backoff_factor: float = 0.5
    growth_interval: int = 2000
    min_scale: float = 1.0
    max_grad_norm: float = 1.0
    max_consecutive_skips: int = 10
    lr_backoff_on_circuit_break: float = 0.5
    debug_nan_hooks: bool = False

    def validate(self) -> None:
        if self.dtype not in ("fp16", "bf16", "fp32"):
            raise ValueError(f"precision.dtype must be fp16|bf16|fp32, got {self.dtype}")
        if self.init_scale <= 0.0:
            raise ValueError("precision.init_scale must be > 0")
        if not (0.0 < self.backoff_factor < 1.0):
            raise ValueError("precision.backoff_factor must be in (0, 1)")
        if self.growth_factor <= 1.0:
            raise ValueError("precision.growth_factor must be > 1.0")
        if self.max_grad_norm <= 0.0:
            raise ValueError("precision.max_grad_norm must be > 0")
        if self.max_consecutive_skips < 1:
            raise ValueError("precision.max_consecutive_skips must be >= 1")
        if not (0.0 < self.lr_backoff_on_circuit_break <= 1.0):
            raise ValueError("precision.lr_backoff_on_circuit_break must be in (0, 1]")


@dataclass
class DataSourceSpec:
    """Single dataset specification inside a simultaneous multi-task mixture."""

    name: str
    dataset_name: str
    dataset_config: Optional[str] = None
    local_dir: Optional[str] = None
    train_split: str = "train"
    val_split: str = "validation"
    src_field: str = "de"
    tgt_field: str = "en"
    nested_translation_key: Optional[str] = None
    task_prefix: str = ""
    task_mode: Literal["pair", "text_completion"] = "pair"
    weight: float = 1.0
    exclude_religious_ur: bool = False

    def validate(self) -> None:
        if not self.name or not self.dataset_name:
            raise ValueError("Each DataSourceSpec requires non-empty 'name' and 'dataset_name'")
        if self.task_mode not in ("pair", "text_completion"):
            raise ValueError(
                f"DataSourceSpec '{self.name}' task_mode invalid: {self.task_mode}"
            )
        if self.weight <= 0.0:
            raise ValueError(f"DataSourceSpec '{self.name}' weight must be > 0, got {self.weight}")


@dataclass
class DataConfig:
    """Dataset, streaming, multi-task mixture, tokenization, and batching configuration."""

    dataset_type: Literal[
        "hf_seq2seq", "hf_span_corrupt", "synthetic_reasoning", "multi_seq2seq"
    ] = "hf_seq2seq"
    dataset_name: str = "wmt/wmt14"
    dataset_config: Optional[str] = "de-en"
    train_split: str = "train"
    val_split: str = "validation"
    src_field: str = "de"
    tgt_field: str = "en"
    text_field: str = "text"
    nested_translation_key: Optional[str] = "translation"
    task_mode: Literal["pair", "text_completion"] = "pair"
    streaming: bool = True
    cache_dir: str = "datasets/.hf_cache"
    local_dir: Optional[str] = None
    shuffle_buffer: int = 10000
    sources: list[DataSourceSpec] = field(default_factory=list)
    virtual_epoch_size: int = 500000
    tokenizer_name: str = "google/flan-t5-base"
    max_src_len: int = 192
    max_tgt_len: int = 192
    pad_to_multiple_of: int = 8
    num_workers: int = 0
    synthetic_train_size: int = 50000
    synthetic_val_size: int = 1000
    synthetic_task: Literal["chain_arith", "sort_reverse"] = "chain_arith"
    synthetic_steps: int = 5
    span_noise_density: float = 0.15
    span_mean_length: float = 3.0

    def validate(self) -> None:
        if self.dataset_type not in (
            "hf_seq2seq",
            "hf_span_corrupt",
            "synthetic_reasoning",
            "multi_seq2seq",
        ):
            raise ValueError(f"data.dataset_type invalid: {self.dataset_type}")
        if self.dataset_type == "multi_seq2seq":
            if not self.sources:
                raise ValueError("data.sources must be non-empty when dataset_type='multi_seq2seq'")
            for src in self.sources:
                src.validate()
        if self.task_mode not in ("pair", "text_completion"):
            raise ValueError(f"data.task_mode invalid: {self.task_mode}")
        if self.max_src_len < 4 or self.max_tgt_len < 4:
            raise ValueError("data.max_src_len and data.max_tgt_len must be >= 4")
        if self.pad_to_multiple_of < 1:
            raise ValueError("data.pad_to_multiple_of must be >= 1")
        if not (0.0 < self.span_noise_density < 1.0):
            raise ValueError("data.span_noise_density must be in (0, 1)")


@dataclass
class OptimConfig:
    """Optimizer, schedule, and regularization hyperparameters."""

    lr: float = 3e-4
    min_lr_ratio: float = 0.05
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-6
    warmup_steps: int = 1000
    total_steps: int = 50000
    label_smoothing: float = 0.05
    schedule_type: Literal["cosine", "wsd", "sinusoidal"] = "cosine"
    wsd_decay_ratio: float = 0.25
    sin_cycles: float = 5.0
    sin_amplitude: float = 0.25

    def validate(self) -> None:
        if self.lr <= 0.0:
            raise ValueError("optim.lr must be > 0")
        if not (0.0 <= self.min_lr_ratio <= 1.0):
            raise ValueError("optim.min_lr_ratio must be in [0, 1]")
        if self.weight_decay < 0.0:
            raise ValueError("optim.weight_decay must be >= 0")
        if self.eps <= 0.0:
            raise ValueError("optim.eps must be > 0")
        if self.total_steps < 1:
            raise ValueError("optim.total_steps must be >= 1")
        if not (0.0 <= self.label_smoothing < 1.0):
            raise ValueError("optim.label_smoothing must be in [0, 1)")
        if self.schedule_type not in ("cosine", "wsd", "sinusoidal"):
            raise ValueError(f"optim.schedule_type invalid: {self.schedule_type}")
        if not (0.0 < self.wsd_decay_ratio < 1.0):
            raise ValueError(f"optim.wsd_decay_ratio must be in (0, 1), got {self.wsd_decay_ratio}")
        if self.sin_cycles <= 0.0:
            raise ValueError(f"optim.sin_cycles must be > 0, got {self.sin_cycles}")
        if not (0.0 <= self.sin_amplitude <= 0.9):
            raise ValueError(f"optim.sin_amplitude must be in [0, 0.9], got {self.sin_amplitude}")


@dataclass
class TrainConfig:
    """Training loop, evaluation, checkpointing, and logging configuration."""

    output_dir: str = "outputs/default"
    seed: int = 42
    batch_size: int = 32
    grad_accum_steps: int = 4
    eval_every: int = 500
    eval_batches: int = 32
    eval_extra_loops: list[int] = field(default_factory=lambda: [4, 8, 12])
    log_every: int = 20
    save_every: int = 1000
    keep_last_checkpoints: int = 3
    enable_tensorboard: bool = True
    enable_wandb: bool = False
    wandb_project: str = "looped-seq2seq"
    auto_plot_jpg: bool = True
    plot_every: int = 10
    max_gen_tokens: int = 64
    num_gen_samples: int = 32
    sample_log_every: int = 40
    num_logged_train_samples: int = 3
    num_logged_eval_samples: int = 5
    length_bucket: bool = False
    progressive_depth: bool = False

    def validate(self) -> None:
        if self.batch_size < 1:
            raise ValueError("train.batch_size must be >= 1")
        if self.grad_accum_steps < 1:
            raise ValueError("train.grad_accum_steps must be >= 1")
        if self.eval_every < 1 or self.log_every < 1 or self.save_every < 1:
            raise ValueError("train.eval_every, log_every, save_every must be >= 1")
        if self.sample_log_every < 1:
            raise ValueError("train.sample_log_every must be >= 1")
        if self.plot_every < 1:
            raise ValueError("train.plot_every must be >= 1")
        if self.num_logged_train_samples < 0 or self.num_logged_eval_samples < 0:
            raise ValueError("train.num_logged_*_samples must be >= 0")


@dataclass
class MLMConfig:
    """YAML-controlled Masked Language Modeling (MLM) auxiliary objective & task."""

    enabled: bool = False
    mask_prob: float = 0.15
    replace_mask_prob: float = 0.80
    replace_random_prob: float = 0.10
    encoder_loss_weight: float = 0.25
    task_weight: float = 0.15
    task_prefix: str = "fill masks: "

    def validate(self) -> None:
        if not (0.0 < self.mask_prob < 1.0):
            raise ValueError(f"mlm.mask_prob must be in (0, 1), got {self.mask_prob}")
        if not (0.0 <= self.replace_mask_prob <= 1.0) or not (0.0 <= self.replace_random_prob <= 1.0):
            raise ValueError("mlm.replace_mask_prob and mlm.replace_random_prob must be in [0, 1]")
        if self.replace_mask_prob + self.replace_random_prob > 1.0 + 1e-9:
            raise ValueError("mlm.replace_mask_prob + mlm.replace_random_prob must be <= 1.0")
        if self.encoder_loss_weight < 0.0:
            raise ValueError(f"mlm.encoder_loss_weight must be >= 0.0, got {self.encoder_loss_weight}")
        if self.task_weight <= 0.0:
            raise ValueError(f"mlm.task_weight must be > 0.0, got {self.task_weight}")


@dataclass
class ExperimentConfig:
    """Top-level experiment configuration combining all sub-configs."""

    model: ModelConfig = field(default_factory=ModelConfig)
    precision: PrecisionConfig = field(default_factory=PrecisionConfig)
    data: DataConfig = field(default_factory=DataConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    mlm: MLMConfig = field(default_factory=MLMConfig)

    def validate(self) -> None:
        self.model.validate()
        self.precision.validate()
        self.data.validate()
        self.optim.validate()
        self.train.validate()
        self.mlm.validate()

    def to_dict(self) -> dict[str, Any]:
        return _normalize_for_yaml(asdict(self))

    def to_yaml(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(self.to_dict(), fh, sort_keys=False)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ExperimentConfig":
        cfg = _build_dataclass(cls, raw or {})
        cfg.validate()
        return cfg

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        in_path = Path(path)
        with in_path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"Config YAML must be a mapping, got {type(raw).__name__}")
        return cls.from_dict(raw)

    def with_overrides(self, overrides: list[str]) -> "ExperimentConfig":
        """Return a validated copy with dotted `key=value` CLI overrides applied."""
        data = self.to_dict()
        for item in overrides:
            if "=" not in item:
                raise ValueError(f"Invalid override '{item}'; expected key=value")
            dotted_key, raw_val = item.split("=", 1)
            keys = dotted_key.strip().split(".")
            # Convenience alias: train.total_steps -> optim.total_steps
            if keys == ["train", "total_steps"]:
                keys = ["optim", "total_steps"]
            cursor: dict[str, Any] = data
            for k in keys[:-1]:
                if k not in cursor or not isinstance(cursor[k], dict):
                    raise KeyError(f"Unknown config section '{k}' in override '{item}'")
                cursor = cursor[k]
            leaf = keys[-1]
            if leaf not in cursor:
                raise KeyError(f"Unknown config key '{dotted_key}' in override '{item}'")
            cursor[leaf] = yaml.safe_load(raw_val)
        return ExperimentConfig.from_dict(data)


def _normalize_for_yaml(obj: Any) -> Any:
    if isinstance(obj, tuple):
        return [_normalize_for_yaml(v) for v in obj]
    if isinstance(obj, list):
        return [_normalize_for_yaml(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _normalize_for_yaml(v) for k, v in obj.items()}
    return copy.deepcopy(obj)


def _coerce_value(value: Any, target_type: Any) -> Any:
    origin = get_origin(target_type)
    if is_dataclass(target_type) and isinstance(value, dict):
        return _build_dataclass(target_type, value)
    if origin is tuple and isinstance(value, (list, tuple)):
        return tuple(value)
    if origin is list and isinstance(value, list):
        args = get_args(target_type)
        if args and is_dataclass(args[0]):
            return [_build_dataclass(args[0], item) if isinstance(item, dict) else item for item in value]
    if value is None:
        return None
    if origin is not None:
        args = get_args(target_type)
        for arg in args:
            if arg is type(None):
                continue
            if is_dataclass(arg) and isinstance(value, dict):
                return _build_dataclass(arg, value)
    return value


def _build_dataclass(cls: Type[T], raw: dict[str, Any]) -> T:
    hints = get_type_hints(cls)
    valid_fields = {f.name: f for f in fields(cls)}
    unknown = set(raw.keys()) - set(valid_fields.keys())
    if unknown:
        raise KeyError(f"Unknown fields for {cls.__name__}: {sorted(unknown)}")
    kwargs: dict[str, Any] = {}
    for name, value in raw.items():
        kwargs[name] = _coerce_value(value, hints[name])
    return cls(**kwargs)
