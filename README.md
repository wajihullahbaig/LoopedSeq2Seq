# LoopedSeq2Seq

**Thinking Deeper, Not Wider: Dual-Looped Latent Reasoning for Sequence-to-Sequence Transformers on a Single 16 GB GPU**

![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C?logo=pytorch&logoColor=white)
![Precision](https://img.shields.io/badge/Precision-FP16%20Safe-059669)
![GPU](https://img.shields.io/badge/VRAM-16%20GB%20RTX%205000-2563EB)
![Tests](https://img.shields.io/badge/Tests-35%2F35%20Passing-16A34A)
![Tasks](https://img.shields.io/badge/Tasks-6%20Pure%20NLP%20%2B%20MLM-0D9488)
![From Scratch](https://img.shields.io/badge/Architecture-Pure%20PyTorch%20From%20Scratch-7C3AED)

A clean, modular, strictly-typed **Dual-Looped Encoder–Decoder Transformer** written from scratch in pure PyTorch, where **both the encoder and the decoder** iterate a weight-shared recurrent core across latent thought steps. Synthesizing breakthroughs from 2025–2026 looped-transformer literature with two toggleable dual-looped novelties, **LoopedSeq2Seq** scales effective depth up to **34 + 34 = 68 layers (~287M effective parameters)** from a compact **50.6M physical parameter** footprint—trained safely in **FP16** with zero overflows, full checkpoint resumability, cumulative token tracking, loop-depth sweeps, and live publication-grade `.jpg` telemetry plots.

---

## Architecture Diagrams

### 1. Dual-Looped Encoder–Decoder Architecture

```mermaid
flowchart LR
    classDef io fill:#0F172A,stroke:#334155,stroke-width:1.5px,color:#F8FAFC
    classDef enc fill:#EEF2FF,stroke:#4F46E5,stroke-width:2px,color:#1E1B4B
    classDef encCore fill:#E0E7FF,stroke:#3730A3,stroke-width:2.5px,color:#1E1B4B
    classDef bank fill:#F0FDFA,stroke:#0D9488,stroke-width:2px,color:#134E4A
    classDef dec fill:#F5F3FF,stroke:#7C3AED,stroke-width:2px,color:#2E1065
    classDef decCore fill:#EDE9FE,stroke:#5B21B6,stroke-width:2.5px,color:#2E1065
    classDef obj fill:#FFF1F2,stroke:#E11D48,stroke-width:2px,color:#881337

    SRC(["Source Tokens"]):::io

    subgraph S_ENC["Looped Encoder  ·  14 Eff. Layers @ T=6"]
        direction TB
        EP["Prelude (1 Block) + Zero-Safe RMSNorm"]:::enc
        EC["Shared Core (2 Blocks × T_enc)"]:::encCore
        ECO["Coda (1 Block) + Final RMSNorm"]:::enc
        EP ==> EC ==> ECO
    end

    subgraph S_MEM["Memory Bank  ·  Novelty 1"]
        direction TB
        M0["Surface Memory (post-prelude)"]:::bank
        M1["Mid Memory (t = T_enc / 2)"]:::bank
        M2["Deep Memory (post-coda)"]:::bank
        RTR{{"CrossDepthMemoryRouter\nFP32 Softmax Blend"}}:::bank
        M0 --> RTR
        M1 --> RTR
        M2 --> RTR
    end

    subgraph S_DEC["Looped Decoder  ·  14 Eff. Layers @ T=6"]
        direction TB
        DP["Prelude (1 Block) + BOS 32100"]:::dec
        DC["Shared Core (2 Blocks × T_dec)"]:::decCore
        DCO["Coda (1 Block) + Final RMSNorm"]:::dec
        DP ==> DC ==> DCO
    end

    subgraph S_OBJ["FP32 Streaming Objective"]
        direction TB
        LM["Tied LM Head\nSoft-Capped FP32"]:::obj
        OURO["Ouro Weighted CE\n+ KL(p ‖ Uniform)"]:::obj
        CON["Contractive Loss\n(Novelty 2)"]:::obj
        LM ==> OURO
    end

    TGT(["Target Tokens"]):::io

    SRC ==> EP
    TGT ==> DP
    EP -.-> M0
    EC -.-> M1
    ECO ==> M2
    RTR ==>|"per-loop memory"| DC
    ECO -.-> DCO
    DCO ==> LM
    EC -.->|"BPTT deltas"| CON
    DC -.->|"BPTT deltas"| CON

    style S_ENC fill:#F8FAFC,stroke:#6366F1,stroke-width:2px,color:#1E1B4B
    style S_MEM fill:#F8FAFC,stroke:#14B8A6,stroke-width:2px,color:#134E4A
    style S_DEC fill:#F8FAFC,stroke:#8B5CF6,stroke-width:2px,color:#2E1065
    style S_OBJ fill:#F8FAFC,stroke:#F43F5E,stroke-width:2px,color:#881337
```

### 2. Anatomy of One Recurrent Core Loop Step `t`

```mermaid
flowchart TB
    classDef state fill:#DBEAFE,stroke:#2563EB,stroke-width:2px,color:#1E3A8A
    classDef cond fill:#EDE9FE,stroke:#7C3AED,stroke-width:1.8px,color:#4C1D95
    classDef core fill:#E0E7FF,stroke:#4338CA,stroke-width:2.2px,color:#1E1B4B
    classDef fp32 fill:#DCFCE7,stroke:#16A34A,stroke-width:2px,color:#14532D
    classDef exit fill:#FEF3C7,stroke:#D97706,stroke-width:2px,color:#78350F

    subgraph T1["1  ·  Inputs & Grounding"]
        direction LR
        S_IN(["Latent State sₜ₋₁"]):::state
        X0(["Prelude Anchor x₀"]):::state
        STEP(["Loop Index t"]):::cond
    end

    subgraph T2["2  ·  Huginn + RLD Conditioning"]
        direction LR
        II["InputInjectionAdapter\n0.5·RMS(s) + 0.5·RMS(x₀)"]:::cond
        RDM["RecurrentDepthModulator\nAdaLN-Zero FiLM(t)"]:::cond
        II ==> RDM
    end

    subgraph T3["3  ·  Sandwich-Norm Transformer Core"]
        direction LR
        SA["QK-Norm SDPA + RoPE"]:::core
        CA["Cross-Attn (Decoder)"]:::core
        FF["SwiGLU FFN"]:::core
        SA ==> CA ==> FF
    end

    subgraph T4["4  ·  FP32 Stability & Adaptive Exit"]
        direction LR
        CLIP["Soft L2 Update Clip\nFP32 ‖Δₜ‖ ≤ τ"]:::fp32
        INFI["InfiLoop O(1) Residual\nsₜ = (1−γₜ)sₜ₋₁ + γₜhₜ"]:::fp32
        GATE{{"Ouro Exit Gate\npₜ & Early-Exit"}}:::exit
        S_OUT(["Updated State sₜ"]):::state
        CLIP ==> INFI ==> S_OUT
        INFI -.-> GATE
    end

    S_IN ==> II
    X0 -.-> II
    STEP -.-> RDM
    RDM ==> SA
    FF ==> CLIP
    S_IN -.->|"skip"| CLIP
    S_IN -.->|"stream Dₜ₋₁"| INFI

    style T1 fill:#F8FAFC,stroke:#93C5FD,stroke-width:1.5px,color:#1E3A8A
    style T2 fill:#F8FAFC,stroke:#A78BFA,stroke-width:1.5px,color:#4C1D95
    style T3 fill:#F8FAFC,stroke:#818CF8,stroke-width:1.5px,color:#1E1B4B
    style T4 fill:#F8FAFC,stroke:#4ADE80,stroke-width:1.5px,color:#14532D
```

### 3. Multi-Dataset Resumable FP16 System & Live Telemetry

```mermaid
flowchart LR
    classDef data fill:#CCFBF1,stroke:#0D9488,stroke-width:1.8px,color:#134E4A
    classDef guard fill:#FEF3C7,stroke:#D97706,stroke-width:2px,color:#78350F
    classDef engine fill:#EEF2FF,stroke:#4F46E5,stroke-width:2.2px,color:#1E1B4B
    classDef ckpt fill:#FFE4E6,stroke:#E11D48,stroke-width:1.8px,color:#881337
    classDef out fill:#DCFCE7,stroke:#16A34A,stroke-width:1.8px,color:#14532D

    subgraph S_DATA["datasets/  (4.57M Pure-NLP Arrow + 32k BPE)"]
        direction TB
        D1["OPUS-100 EN→UR · 754K (20%)"]:::data
        D2["OPUS-100 EN→AR · 1.0M (20%)"]:::data
        D3["OPUS-100 DE→EN · 1.0M (16%)"]:::data
        D4["WikiText-103 Completion · 1.8M (15%)"]:::data
        D5["SAMSum Summary · 14.7K (14%)"]:::data
        D6["Auto-MLM (EN/UR/AR/DE) · (15%)"]:::data
    end

    subgraph S_RUN["FP16 Engine  ·  RTX 5000 16 GB"]
        direction TB
        PRE["GPU Pre-Flight VRAM Check\n+ 4-Lang BPE (&lt;mask&gt;=4)"]:::guard
        AMP["FP16 Autocast (cache_enabled=False)\n+ Zero-Safe RMSNorm + Encoder MLM"]:::engine
        CB["Circuit Breaker\nLR Backoff & Rollback"]:::guard
        PRE ==> AMP
        AMP -.->|"on NaN/Inf"| CB
    end

    subgraph S_SAVE["outputs/  (Atomic & Resumable)"]
        direction TB
        CK["Checkpoints (best / step / last_healthy)\nModel + AdamW + RNG + Tokens"]:::ckpt
        LOG["train.log + metrics.jsonl\n+ TensorBoard + samples_*.jsonl"]:::out
        JPG["6 Live JPG Plots (RTL Urdu/Arabic)\n+ eval-depths + InferenceEngine"]:::out
    end

    D1 & D2 & D3 & D4 & D5 & D6 ==> AMP
    AMP ==> CK
    CK -.->|"--resume auto"| AMP
    AMP ==> LOG ==> JPG

    style S_DATA fill:#F8FAFC,stroke:#14B8A6,stroke-width:2px,color:#134E4A
    style S_RUN fill:#F8FAFC,stroke:#6366F1,stroke-width:2px,color:#1E1B4B
    style S_SAVE fill:#F8FAFC,stroke:#22C55E,stroke-width:2px,color:#14532D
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
| [`configs/multitask_16gb.yaml`](configs/multitask_16gb.yaml) *(6-Task Pure NLP + MLM)* | 50.6M | 129.3M | 14 / 14 | 32 x (128+128) | **8.83** | 6.09 GiB | 9,617 *(profile)* / 2,000–6,200 *(live w/ plots)* |
| [`configs/base_16gb_wmt14.yaml`](configs/base_16gb_wmt14.yaml) | 50.6M | 129.3M | 14 / 14 | 32 x (192+192) | **12.79** | 2.13 GiB | 10,433 |
| [`configs/large_16gb_opus100.yaml`](configs/large_16gb_opus100.yaml) | 96.8M | 262.1M | 14 / 14 | 16 x (192+192) | **7.03** | 7.89 GiB | 7,877 |

### 2. Pure-NLP 6-Task Simultaneous Training (Zero Math, Auto-Enabled MLM)

Trained from scratch on **4.57M local pure-NLP rows** using a custom **`32,128`-vocab multilingual ByteLevel BPE tokenizer** (`datasets/nlp_bpe_32k.json`: `unks=0, roundtrip_ok=True` across **English, Urdu, Arabic, and German**, plus `<mask>=4`) with parallel-corpus quality filters:
- **EN → UR** (`Helsinki-NLP/opus-100 en-ur`, 754K train, 20% weight, `92.3%` val filter pass)
- **EN → AR** (`Helsinki-NLP/opus-100 ar-en`, 1.0M train, 20% weight, `98.8%` val filter pass)
- **DE → EN** (`Helsinki-NLP/opus-100 de-en`, 1.0M train, 16% weight, `92.0%` val filter pass)
- **WikiText-103 Text Completion** (`Salesforce/wikitext`, 1.8M raw rows, 15% weight, punctuation-cleaned 44-word contiguous window)
- **SAMSum Dialogue Summarization** (`knkarthick/samsum`, 14.7K train, 14% weight, `100.0%` val pass)
- **Multilingual Masked Language Modeling** (auto-enabled via `mlm.enabled: true` in YAML, 15% weight, BERT 80/10/10 masking across EN/UR/AR/DE + masked-only FP32 encoder MLM loss `enc_w=0.25`)

| Step | Samples | Tokens Seen (`↑`) | Train CE (`↓`) | Val Loss (`↓`) | Val PPL (`↓`) | Val Tok Acc (`↑`) | Val MLM Acc (`↑`) | BLEU-4 (`↑`) | ROUGE-L (`↑`) | FP16 Overflows (`↓`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 32 | 0.003M | 10.4699 | — | — | — | — | — | — | **0** |
| 250 | 8,000 | 0.547M | 7.0316 | 6.8630 | 956.26 | 11.29% | 15.08% | 0.18 | 7.12 | **0** |
| 500 | 16,000 | 1.090M | 6.6456 | 6.4889 | 657.79 | 13.26% | 12.76% | 0.26 | 7.48 | **0** |
| 750 | 24,000 | 1.630M | 6.5539 | 6.2964 | 542.61 | 14.47% | 15.09% | 0.23 | 10.49 | **0** |
| 1,000 | 32,000 | 2.182M | 6.3110 | 6.1546 | 470.86 | 15.87% | 16.55% | 0.39 | 7.88 | **0** |
| 1,250 | 40,000 | 2.718M | 5.9542 | 6.0943 | 443.31 | 15.96% | 15.38% | 0.18 | 6.87 | **0** |
| 1,500 | 48,000 | 3.269M | 6.0933 | 5.9922 | 400.31 | 16.37% | 19.14% | 0.25 | **11.00** | **0** |
| **1,750 (`best.pt`)** | **56,000** | **3.814M** | 6.2731 | **5.8814** | **358.31** | **17.81%** | **19.94%** | **1.07** | 10.26 | **0** |

*GradScaler remained locked at `16,384` across all 1,750 steps with **0 NaN losses and 0 gradient overflows**. Peak allocated VRAM held steady at **8.83 GiB** (`max |activation| ≈ 19–21`, >3,000× below FP16 max `65,504`). The saved checkpoint is fully resumable toward step `3,500` via `--resume auto`.*

### 3. Loop-Depth Sweep & Asymmetric Encoder/Decoder Ablation (`step 1750`, `26,557` Eval Tokens/Config)

| `(Enc, Dec)` Loops | Effective Layers | Effective Params | Val Loss (`↓`) | Val PPL (`↓`) | Tok Acc % (`↑`) | Enc Delta (`↓`) | Dec Delta (`↓`) | Latency ms (`↓`) | Throughput tok/s (`↑`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `(1, 1)` | 4 + 4L | 50.6M | 5.8970 | 364.0 | 17.86% | 0.0088 | 0.0951 | **252.7** | **8,758** |
| `(2, 2)` | 6 + 6L | 66.4M | 5.8936 | 362.7 | 17.84% | 0.0074 | 0.0495 | 304.1 | 7,279 |
| `(4, 4)` | 10 + 10L | 97.8M | 5.8921 | 362.2 | **17.97%** | 0.0064 | 0.0243 | 472.9 | 4,680 |
| **`(6, 6)`** *(best sym)* | 14 + 14L | 129.3M | **5.8920** | **362.1** | 17.92% | **0.0064** | 0.0181 | 650.2 | 3,404 |
| `(8, 8)` | 18 + 18L | 160.8M | 5.8934 | 362.6 | 17.87% | 0.0068 | 0.0172 | 805.4 | 2,748 |
| `(12, 12)` | 26 + 26L | 223.8M | 5.8997 | 364.9 | 17.75% | 0.0077 | 0.0146 | 1,139.4 | 1,942 |
| `(16, 16)` | 34 + 34L | 286.7M | 5.9090 | 368.3 | 17.68% | 0.0088 | **0.0141** | 1,475.1 | 1,500 |
| **`(2, 6)`** *(best overall)* | 6 + 14L | 102.0M | **5.8912** | **361.8** | 17.95% | 0.0074 | 0.0181 | 487.6 | 4,539 |
| `(6, 2)` *(asym)* | 14 + 6L | 93.6M | 5.8945 | 363.0 | 17.78% | 0.0064 | 0.0495 | 451.5 | 4,902 |
| `(12, 6)` *(asym)* | 26 + 14L | 170.2M | 5.8935 | 362.7 | 17.93% | 0.0077 | 0.0181 | 862.9 | 2,565 |
| `(6, 12)` *(asym)* | 14 + 26L | 182.8M | 5.8984 | 364.5 | 17.75% | 0.0064 | 0.0146 | 915.0 | 2,419 |

*Key insight: smooth U-shaped depth scaling with **`T=(6,6)`** optimal among symmetric configs (`depth_gain = 0.0051` vs `T=1`) and **`T=(2,6)`** best overall (`5.8912`), while extrapolating to **68 effective layers (`T=16`)** incurs only a `+0.0170` overthinking gap with zero divergence.*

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

# 1. Run full test suite (35 tests, includes CUDA FP16 stress, MLM, Urdu/Arabic BPE & VRAM checks)
& $PY -m pytest -v

# 2. Download all 5 pure-NLP datasets into datasets/ and build the 32k 4-lang BPE tokenizer (<mask>=4)
& $PY -m looped_seq2seq.cli download-dataset --config configs/multitask_16gb.yaml

# 3. Profile live GPU VRAM & throughput before training
& $PY -m looped_seq2seq.cli profile-vram --config configs/multitask_16gb.yaml

# 4. Launch resumable 6-task pure-NLP + auto-MLM training (logs, checkpoints & live JPGs in outputs/)
& $PY -m looped_seq2seq.cli train --config configs/multitask_16gb.yaml --resume auto

# 5. Sweep symmetric & asymmetric encoder/decoder loop depths -> 05_loop_depth_sweep.jpg
& $PY -m looped_seq2seq.cli eval-depths `
  --config configs/multitask_16gb.yaml `
  --checkpoint outputs/nlp_multitask/checkpoints/best.pt `
  --loops 1 2 4 6 8 12 16

# 6. Run standalone inference (test-time depth extrapolation + repetition-free decoding)
& $PY -m looped_seq2seq.cli generate `
  --checkpoint outputs/nlp_multitask/checkpoints/best.pt `
  --text "translate English to Urdu: The weather is very pleasant today." `
  --enc-loops 10 --dec-loops 10

# 7. Re-render all 6 JPG charts on demand (with joined RTL Urdu/Arabic shaping)
& $PY -m looped_seq2seq.cli plot-metrics --run-dir outputs/nlp_multitask
```

### Local Directories (Gitignored)
- `datasets/` — local Arrow datasets (`opus100_en_ur/`, `opus100_ar_en/`, `opus100_de_en/`, `wikitext103/`, `samsum/`), `nlp_bpe_32k.json`, & `.hf_cache/`.
- `outputs/` — per-run logs (`train.log`, `inference.log`), `metrics.jsonl`, `depth_sweep.json`, `samples_*.jsonl`, `tokenizer.json`, TensorBoard (`tb/`), atomic `checkpoints/`, and live `plots/*.jpg`.

### Included Configs
- [`configs/multitask_16gb.yaml`](configs/multitask_16gb.yaml) — **recommended default**: 6-task pure-NLP simultaneous training (EN→UR, EN→AR, DE→EN, WikiText completion, SAMSum summarization + YAML auto-enabled MLM)
- [`configs/opus100_de_en_16gb.yaml`](configs/opus100_de_en_16gb.yaml) — local 1M-pair German→English
- [`configs/base_16gb_wmt14.yaml`](configs/base_16gb_wmt14.yaml) — streaming 4.5M-pair WMT14 DE→EN
- [`configs/base_16gb_c4_denoise.yaml`](configs/base_16gb_c4_denoise.yaml) — streaming C4 English T5-style span corruption
- [`configs/large_16gb_opus100.yaml`](configs/large_16gb_opus100.yaml) — larger 96.8M physical / 262.1M effective parameter model
- [`configs/smoke_reasoning.yaml`](configs/smoke_reasoning.yaml) — zero-network synthetic benchmark (unit tests only)
