# LoopedSeq2Seq

**Thinking Deeper, Not Wider: Dual-Looped Latent Reasoning for Sequence-to-Sequence Transformers on a Single 16 GB GPU**

![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C?logo=pytorch&logoColor=white)
![Precision](https://img.shields.io/badge/Precision-FP16%20Safe-059669)
![GPU](https://img.shields.io/badge/VRAM-16%20GB%20RTX%205000-2563EB)
![Tests](https://img.shields.io/badge/Tests-28%2F28%20Passing-16A34A)
![From Scratch](https://img.shields.io/badge/Architecture-Pure%20PyTorch%20From%20Scratch-7C3AED)

A clean, modular, strictly-typed **Dual-Looped Encoder–Decoder Transformer** written from scratch in pure PyTorch, where **both the encoder and the decoder** iterate a weight-shared recurrent core across latent thought steps. Synthesizing breakthroughs from 2025–2026 looped-transformer literature with two toggleable dual-looped novelties, **LoopedSeq2Seq** scales effective depth up to **34 + 34 = 68 layers (~287M effective parameters)** from a compact **50.6M physical parameter** footprint—trained safely in **FP16** with zero overflows, full checkpoint resumability, cumulative token tracking, loop-depth sweeps, and live publication-grade `.jpg` telemetry plots.

---

## Architecture Diagrams

### 1. Dual-Looped Encoder–Decoder Architecture

```mermaid
flowchart TB
    classDef inputNode fill:#E0F2FE,stroke:#0284C7,stroke-width:1.5px,color:#0F172A
    classDef encNode fill:#EEF2FF,stroke:#4F46E5,stroke-width:1.8px,color:#1E1B4B
    classDef bankNode fill:#CCFBF1,stroke:#0D9488,stroke-width:1.8px,color:#134E4A
    classDef decNode fill:#F5F3FF,stroke:#7C3AED,stroke-width:1.8px,color:#2E1065
    classDef lossNode fill:#FFE4E6,stroke:#E11D48,stroke-width:1.8px,color:#881337

    SRC["Source Tokens (B, S)"]:::inputNode
    TGT["Shifted Target Tokens [BOS, y0..yL-2]"]:::inputNode

    subgraph ENC["Looped Transformer Encoder (Prelude -> Core x T_enc -> Coda)"]
        SE["Embed + Zero-Safe RMSNorm"]:::encNode
        EP["Prelude (1 Sandwich Block)"]:::encNode
        EC["Shared Core (2 Blocks x T_enc loops)"]:::encNode
        ECO["Coda (1 Block) + Final RMSNorm"]:::encNode
        SE --> EP --> EC --> ECO
    end

    subgraph MEM["Multi-Depth Encoder Memory Bank & Router (Novelty 1)"]
        M0["Surface Memory (Post-Prelude)"]:::bankNode
        M1["Mid Memory (t = T_enc / 2)"]:::bankNode
        M2["Deep Memory (Post-Coda)"]:::bankNode
        RTR["CrossDepthMemoryRouter (FP32 Softmax)"]:::bankNode
        M0 --> RTR
        M1 --> RTR
        M2 --> RTR
    end

    subgraph DEC["Looped Transformer Decoder (Prelude -> Core x T_dec -> Coda)"]
        TE["Embed + Zero-Safe RMSNorm"]:::decNode
        DP["Prelude (1 Sandwich Block)"]:::decNode
        DC["Shared Core (2 Blocks x T_dec loops)"]:::decNode
        DCO["Coda (1 Block) + Final RMSNorm"]:::decNode
        TE --> DP --> DC --> DCO
    end

    subgraph OBJ["FP32 Streaming Objective & Regularizers"]
        LM["Tied LM Head (Soft-Capped FP32)"]:::lossNode
        OURO["Streaming Ouro CE + KL(p || Uniform)"]:::lossNode
        CON["Contractive Trajectory Loss (Novelty 2)"]:::lossNode
        LM --> OURO
    end

    SRC --> SE
    TGT --> TE
    EP -.-> M0
    EC -.-> M1
    ECO --> M2
    RTR -->|"Per-loop blended memory"| DC
    ECO -.-> DCO
    DCO --> LM
    EC -.->|"Active BPTT deltas"| CON
    DC -.->|"Active BPTT deltas"| CON
```

### 2. Inside One Recurrent Core Loop Step `t`

```mermaid
flowchart LR
    classDef stateNode fill:#DBEAFE,stroke:#2563EB,stroke-width:1.6px,color:#1E3A8A
    classDef modNode fill:#EDE9FE,stroke:#7C3AED,stroke-width:1.6px,color:#4C1D95
    classDef blockNode fill:#E0E7FF,stroke:#4338CA,stroke-width:1.8px,color:#1E1B4B
    classDef stabNode fill:#DCFCE7,stroke:#16A34A,stroke-width:1.6px,color:#14532D
    classDef gateNode fill:#FEF3C7,stroke:#D97706,stroke-width:1.6px,color:#78350F

    S["State s_{t-1}"]:::stateNode
    X0["Prelude Anchor x_0"]:::stateNode
    II["InputInjectionAdapter"]:::modNode
    RDM["RecurrentDepthModulator (AdaLN-zero)"]:::modNode
    CORE["Sandwich RMSNorm + QK-Norm SDPA + SwiGLU"]:::blockNode
    CLIP["Soft L2 Update Clip (FP32)"]:::stabNode
    INFI["InfiLoop O(1) Residual (FP32)"]:::stabNode
    GATE["Ouro AdaptiveExitGate (p_t)"]:::gateNode
    SNEXT["State s_t"]:::stateNode

    S --> II
    X0 --> II
    II --> RDM --> CORE --> CLIP --> INFI --> SNEXT
    S -.->|"Residual skip"| CLIP
    S -.->|"Streaming D_{t-1}"| INFI
    SNEXT -.-> GATE
```

### 3. Resumable FP16 Training, Local `datasets/`, & Live `outputs/` Telemetry

```mermaid
flowchart LR
    classDef preNode fill:#E0F2FE,stroke:#0284C7,stroke-width:1.6px,color:#0C4A6E
    classDef dataNode fill:#CCFBF1,stroke:#0D9488,stroke-width:1.6px,color:#115E59
    classDef trainNode fill:#F5F3FF,stroke:#7C3AED,stroke-width:1.6px,color:#4C1D95
    classDef ckptNode fill:#FEF3C7,stroke:#D97706,stroke-width:1.6px,color:#78350F
    classDef outNode fill:#DCFCE7,stroke:#16A34A,stroke-width:1.6px,color:#14532D

    VRAM["GPU Pre-Flight VRAM Check"]:::preNode
    DS["Local Arrow datasets/ (OPUS-100 / WMT14 / C4)"]:::dataNode
    AMP["FP16 Autocast + NumericalGuard + Circuit Breaker"]:::trainNode
    CKPT["Atomic Checkpoints (RNG + Tokens + Scaler)"]:::ckptNode
    TEL["outputs/: train.log + JSONL + TB + Live 6 JPGs"]:::outNode
    SWEEP["eval-depths & Standalone InferenceEngine"]:::outNode

    VRAM --> DS --> AMP --> CKPT
    CKPT -.->|"--resume auto"| AMP
    AMP --> TEL
    CKPT --> SWEEP --> TEL
```

---

## Research Synthesis & Experimental Novelties

| Source | Core Idea Implemented |
|---|---|
| **Saunshi et al. (2025)** — *Reasoning with Latent Thoughts* | Weight-shared recurrent depth as a parameter-efficient scaling axis. |
| **Geiping et al. (NeurIPS 2025)** — *Huginn (`arXiv:2502.05171`)* | `Prelude -> Shared Core -> Coda`, Sandwich RMSNorm, `InputInjectionAdapter`, randomized training depth, and T-BPTT (`bptt_steps`). |
| **Zhu et al. (2025/2026)** — *Ouro (`arXiv:2510.25741`)* | Stick-breaking `AdaptiveExitGate` with entropy-regularized `KL(p || Uniform)` objective and early exit support. |
| **Li et al. (2026)** — *InfiLoop* | $O(1)$-memory loop-native attention residual accumulated in FP32 to mitigate latent overthinking over deep loops. |
| **RLD (Nov 2026, `arXiv:2611.37814`)** | Sinusoidal `RecurrentDepthModulator` (AdaLN-zero) and per-token FP32 `soft_l2_update_clip`. |

### Two Experimental Dual-Looped Seq2Seq Novelties (Toggleable via YAML)
1. **Cross-Depth Memory Routing (`model.use_cross_memory_router`)** — Gives every decoder loop step `t` a learned FP32 softmax blend over the encoder's trajectory `(surface_memory, mid_memory, deep_memory)`. Initialized deep-biased (`~0.79`) and empirically observed to adapt smoothly during training (`0.79 -> 0.66` deep, `0.11 -> 0.17` surface & mid by step 200).
2. **Fixed-Point Contractive Trajectory Loss (`model.trajectory_contraction_weight`)** — Penalizes only *expanding* consecutive updates (`rms(Delta_t) > alpha * rms(Delta_{t-1})`) inside the active BPTT window, encouraging smooth latent convergence (`0.070 -> 0.011` relative delta from `T=1` to `T=16`).

---

## Experimental Results (Quadro RTX 5000 Max-Q, 16 GB VRAM, FP16)

> **Direction legend:** **`↓`** = lower is better | **`↑`** = higher is better

### 1. Hardware VRAM & Throughput Benchmarks

| Config | Physical Params | Effective Params (`T=6,6`) | Effective Layers (Enc/Dec) | Batch x (Src+Tgt) | Peak VRAM (GiB `↓`) | Headroom vs Free (`↑`) | Throughput (tok/s `↑`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| [`configs/base_16gb_wmt14.yaml`](configs/base_16gb_wmt14.yaml) | 50.6M | 129.3M | 14 / 14 | 32 x (192+192) | **12.79** | 2.13 GiB | 10,433 |
| [`configs/large_16gb_opus100.yaml`](configs/large_16gb_opus100.yaml) | 96.8M | 262.1M | 14 / 14 | 16 x (192+192) | **7.03** | 7.89 GiB | 7,877 |
| [`configs/opus100_de_en_16gb.yaml`](configs/opus100_de_en_16gb.yaml) | 50.6M | 129.3M | 14 / 14 | 32 x (128+128) | **9.93** | 4.99 GiB | 2,543 *(real data w/ plots)* |

*Note: `opus100_de_en_16gb` includes live CPU tokenization, validation, and atomic 180-DPI `.jpg` rendering every 10 steps; steady-state compute throughput on the same model without plotting is ~10,400 tok/s.*

### 2. OPUS-100 (`de-en`, 1M Train Pairs) Resumable Training Progression

Trained from scratch on local Arrow splits (`datasets/opus100_de_en`: `1,000,000` train / `2,000` val / `2,000` test), **Stage 1 (`steps 1 -> 150`)** then seamlessly resumed via **`--resume auto` (`steps 150 -> 200`, `12,800` samples seen)**:

| Step | Stage | Train Loss (`↓`) | Val Loss (`↓`) | Val PPL (`↓`) | Val Tok Acc % (`↑`) | Val ROUGE-L (`↑`) | Val BLEU-4 (`↑`) | FP16 Overflows (`↓`) | Peak VRAM GiB (`↓`) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | Stage 1 | 10.4826 | — | — | — | — | — | **0** | 5.85 |
| 50 | Stage 1 | 8.6887 | 8.9774 | 7,921.7 | 9.10% | 0.00 | 0.00 | **0** | 9.72 |
| 100 | Stage 1 | 7.4666 | 7.7249 | 2,264.1 | 13.80% | 1.19 | 0.01 | **0** | 9.72 |
| 150 | Stage 1 End | 6.3880 | 6.7304 | 837.5 | 15.80% | 4.90 | **0.19** | **0** | 9.88 |
| 200 | **Resumed (`--resume auto`)** | **6.1055** | **6.4608** | **639.6** | **16.90%** | **5.08** | 0.14 | **0** | 9.93 |

*GradScaler remained locked at `16,384` across all 200 steps with **0 NaN losses and 0 gradient overflows**. Resumed Stage 2 logged **0.131M tokens** (`131,363` non-pad tokens across steps `151 -> 200`, cumulative token tracking active for all subsequent checkpoints).*

### 3. Loop-Depth Sweep & Asymmetric Encoder/Decoder Ablation (`step 200`, `16,889` Eval Tokens/Config)

| `(Enc, Dec)` Loops | Effective Layers | Effective Params | Val Loss (`↓`) | Val PPL (`↓`) | Tok Acc % (`↑`) | Enc Delta (`↓`) | Dec Delta (`↓`) | Latency ms (`↓`) | Throughput tok/s (`↑`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `(1, 1)` | 4 + 4L | 50.6M | 6.4599 | 639.0 | **17.11%** | 0.0445 | 0.0703 | 99.2 | 14,183 |
| `(2, 2)` | 6 + 6L | 66.4M | 6.4581 | 637.8 | 16.85% | 0.0330 | 0.0397 | **81.1** | **17,351** |
| `(4, 4)` | 10 + 10L | 97.8M | 6.4586 | 638.1 | 16.96% | 0.0235 | 0.0233 | 133.0 | 10,583 |
| `(6, 6)` | 14 + 14L | 129.3M | 6.4608 | 639.6 | 16.90% | 0.0194 | 0.0178 | 173.8 | 8,097 |
| `(8, 8)` | 18 + 18L | 160.8M | 6.4638 | 641.5 | 16.89% | 0.0172 | 0.0151 | 222.7 | 6,320 |
| `(12, 12)` | 26 + 26L | 223.8M | 6.4708 | 646.0 | 16.83% | 0.0150 | 0.0125 | 318.4 | 4,420 |
| `(16, 16)` | 34 + 34L | 286.7M | 6.4785 | 651.0 | 16.74% | **0.0140** | **0.0114** | 417.3 | 3,373 |
| **`(6, 2)`** *(asym)* | 14 + 6L | 93.6M | **6.4534** | **634.8** | 17.04% | 0.0194 | 0.0397 | 124.6 | 11,299 |
| `(2, 6)` *(asym)* | 6 + 14L | 102.0M | 6.4666 | 643.3 | 16.90% | 0.0330 | 0.0178 | 146.6 | 9,600 |
| `(12, 6)` *(asym)* | 26 + 14L | 170.2M | 6.4583 | 638.0 | 16.94% | 0.0150 | 0.0177 | 240.7 | 5,846 |
| `(6, 12)` *(asym)* | 14 + 26L | 182.8M | 6.4747 | 648.5 | 16.89% | 0.0194 | 0.0126 | 277.1 | 5,079 |

*Early-training insight (200 steps): spending extra recurrent depth in the **encoder** (`(6,2)` and `(12,6)`) consistently beats spending extra depth in the **decoder** (`(2,6)` and `(6,12)`), while relative update deltas contract smoothly across all 16 loops with zero divergence (`overthinking_gap = 0.020`).*

---

## Diagnostic Plots (Auto-Generated Live as `.jpg`)

![Loss, Perplexity & Learning Rate](docs/assets/01_loss_and_perplexity.jpg)
![Token Accuracy & Generation Quality](docs/assets/02_quality_and_generation.jpg)
![Recurrent Loop Dynamics & Novelty Telemetry](docs/assets/03_loop_dynamics_and_novelties.jpg)
![FP16 Numerical Health & System Performance](docs/assets/04_fp16_health_and_system.jpg)
![Loop-Depth Scaling & Asymmetric Enc/Dec Sweep](docs/assets/05_loop_depth_sweep.jpg)
![Inferred Input / Output Text Samples](docs/assets/06_inference_samples.jpg)

---

## FP16 Numerical Stability Checklist
- **Zero-vector `RMSNorm` backward guard** — avoids `(1 / sqrt(eps))^depth` gradient explosions on padded/exact-zero tokens across chained `RMSNorm` layers in FP16.
- **Dedicated non-pad T5 BOS token (`32100`)** — prevents decoder position `0` from receiving the frozen zero padding embedding (`pad_token_id=0`).
- **QK-Norm** (RMSNorm on Q and K before SDPA) + **FP32 accumulation** for RMSNorm variance, RoPE, `InfiLoopResidual`, `AdaptiveExitGate`, `CrossDepthMemoryRouter`, contraction loss, logit soft-capping, CE, and KL losses.
- **Safe boolean SDPA masks** — never combines `is_causal=True` with `attn_mask`, never uses `-1e9` in FP16, guarantees zero all-masked rows.
- **`cache_enabled=False` autocast + `torch.clear_autocast_cache()`** — prevents PyTorch 2.5 `CheckpointError` across `no_grad` -> gradient-checkpointed T-BPTT loops.
- **Streaming per-loop Ouro loss** — never holds `T` copies of `(B, L, V)` logits simultaneously in VRAM.
- **FP32 AdamW (`eps=1e-6`)** + **`NumericalGuard`** (`GradScaler` eager init, finite loss/grad checks, consecutive-skip circuit breaker with LR backoff & rollback, optional `NaNDebugHooks`).

---

## Quickstart

```powershell
$env:PYTHONPATH = "c:\Users\Precision\Onus\GitHub\LoopedSeq2Seq\src"
$PY = "C:\Users\Precision\anaconda3\envs\gpt2\python.exe"

# 1. Run full test suite (28 tests, includes CUDA FP16 stress & VRAM budget checks)
& $PY -m pytest -v

# 2. Download OPUS-100 DE-EN (1M pairs) locally into datasets/opus100_de_en/
& $PY -m looped_seq2seq.cli download-dataset --config configs/opus100_de_en_16gb.yaml

# 3. Profile live GPU VRAM & throughput before training
& $PY -m looped_seq2seq.cli profile-vram --config configs/opus100_de_en_16gb.yaml

# 4. Launch resumable training (auto-saves checkpoints, logs, samples, & live JPGs in outputs/)
& $PY -m looped_seq2seq.cli train --config configs/opus100_de_en_16gb.yaml

# 5. Resume training automatically from the latest checkpoint (restores RNG, tokens, scaler)
& $PY -m looped_seq2seq.cli train --config configs/opus100_de_en_16gb.yaml --resume auto

# 6. Sweep symmetric & asymmetric encoder/decoder loop depths -> 05_loop_depth_sweep.jpg
& $PY -m looped_seq2seq.cli eval-depths `
  --config configs/opus100_de_en_16gb.yaml `
  --checkpoint outputs/opus100_de_en/checkpoints/best.pt `
  --loops 1 2 4 6 8 12 16

# 7. Run standalone inference (test-time depth extrapolation supported!)
& $PY -m looped_seq2seq.cli generate `
  --checkpoint outputs/opus100_de_en/checkpoints/best.pt `
  --text "Guten Morgen, wie geht es dir?" `
  --enc-loops 10 --dec-loops 10

# 8. Re-render all 6 JPG charts on demand
& $PY -m looped_seq2seq.cli plot-metrics --run-dir outputs/opus100_de_en
```

### Local Directories (Gitignored)
- `datasets/` — local downloaded HuggingFace Arrow datasets (`opus100_de_en/`) & cache (`.hf_cache/`).
- `outputs/` — per-run logs (`train.log`, `inference.log`), `metrics.jsonl`, `depth_sweep.json`, `samples_*.jsonl`, TensorBoard (`tb/`), atomic `checkpoints/`, and live `plots/*.jpg`.

### Included Configs
- [`configs/opus100_de_en_16gb.yaml`](configs/opus100_de_en_16gb.yaml) — local 1M-pair German->English (recommended default)
- [`configs/base_16gb_wmt14.yaml`](configs/base_16gb_wmt14.yaml) — streaming 4.5M-pair WMT14 DE-EN
- [`configs/base_16gb_c4_denoise.yaml`](configs/base_16gb_c4_denoise.yaml) — streaming C4 English T5-style span corruption
- [`configs/large_16gb_opus100.yaml`](configs/large_16gb_opus100.yaml) — larger 96.8M physical / 262.1M effective parameter model
- [`configs/smoke_reasoning.yaml`](configs/smoke_reasoning.yaml) — zero-network synthetic multi-step arithmetic reasoning benchmark
