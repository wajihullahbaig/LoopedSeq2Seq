# LoopedSeq2Seq

**Thinking Deeper, Not Wider: Dual-Looped Latent Reasoning for Sequence-to-Sequence Transformers on a Single 16 GB GPU**

![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C?logo=pytorch&logoColor=white)
![Precision](https://img.shields.io/badge/Precision-FP16%20Safe-059669)
![GPU](https://img.shields.io/badge/VRAM-16%20GB%20RTX%205000-2563EB)
![Tests](https://img.shields.io/badge/Tests-36%2F36%20Passing-16A34A)
![Tasks](https://img.shields.io/badge/Tasks-8%20Pure%20NLP%20%2B%20MLM-0D9488)
![From Scratch](https://img.shields.io/badge/Architecture-Pure%20PyTorch%20From%20Scratch-7C3AED)

A clean, modular, strictly-typed **Dual-Looped Encoder–Decoder Transformer** written from scratch in pure PyTorch, where **both the encoder and the decoder** iterate a weight-shared recurrent core across latent thought steps. Synthesizing breakthroughs from 2025–2026 looped-transformer literature with three toggleable dual-looped novelties, **LoopedSeq2Seq** scales effective depth up to **38 + 38 = 76 layers (~659M effective params)** from a compact **114.1M physical parameter** footprint—trained safely in **FP16** with zero NaNs, full checkpoint resumability, cumulative token tracking, loop-depth sweeps, and live publication-grade `.jpg` telemetry plots.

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

    subgraph S_DATA["datasets/  (5.94M Raw Pure-NLP Rows + 32k BPE)"]
        direction TB
        D1["OPUS EN→UR · 754K (16%)"]:::data
        D2["OPUS EN→AR · 1.0M (13%)"]:::data
        D3["News EN→AR · 81K (9%)"]:::data
        D4["OPUS DE→EN · 1.0M (12%)"]:::data
        D5["OPUS FR→EN · 1.0M (12%)"]:::data
        D6["WikiText-103 · 1.8M (12%)"]:::data
        D7["CNN/DailyMail · 287K (10%)"]:::data
        D8["SAMSum · 14.7K (6%)"]:::data
        D9["Auto-MLM · (10%)"]:::data
    end

    subgraph S_RUN["FP16 Engine  ·  RTX 5000 16 GB"]
        direction TB
        PRE["GPU Pre-Flight VRAM Check\n+ 32k Multi-Lang BPE (&lt;mask&gt;=4)"]:::guard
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

    D1 & D2 & D3 & D4 & D5 & D6 & D7 & D8 & D9 ==> AMP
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

### Three Experimental Dual-Looped Seq2Seq Novelties (Toggleable via YAML)
1. **Cross-Depth Memory Routing (`model.use_cross_memory_router`)** — Gives every decoder loop step `t` a learned FP32 softmax blend over the encoder's trajectory `(surface_memory, mid_memory, deep_memory)`. Under the progressive-depth curriculum in **V2-A**, the router held **~100% Surface** during shallow warm-up before shifting to deep features; in **V3 Mega (`10k`)** it reached **~78% Deep / ~11% Mid / ~11% Surface**, and by **V4 Mega (`20k`)** converged cleanly to **~86% Deep / ~7% Mid / ~7% Surface**!
2. **Fixed-Point Contractive Trajectory Loss (`model.trajectory_contraction_weight`)** — Penalizes only *expanding* consecutive updates (`rms(Delta_t) > alpha * rms(Delta_{t-1})`) inside the active BPTT window, encouraging convergent latent trajectories without starving early recurrence.
3. **Per-Step LoRA-on-Loops (`model.use_loop_lora`, `model.loop_lora_rank`)** — Zero-initialized, step-indexed low-rank adapters `StepLoRAAdapter` applied after each recurrent core step `t` (`< 0.5%` extra params, `< 0.02 GiB` VRAM). Breaks strict weight-tying rigidity so early loops parse syntax while late loops refine semantics — multiplying real loop-depth gain **10×** (`0.005 -> 0.053` nats vs `T=1`)!

### v2 Training & Speed Innovations
- **WSD (Warmup–Stable–Decay) LR Schedule** (`optim.schedule_type: wsd`) — holds peak LR across 75% of training before a sharp cosine anneal (triggers massive late-stage drops in Val Loss, PPL, BLEU-4, and ROUGE-L).
- **Progressive Loop-Depth Curriculum** (`train.progressive_depth: true`) — ramps max loop depth `2 -> 4 -> 6/8` so embeddings and prelude/coda converge before deep unrolling.
- **Mega-Batch Length Bucketing** (`train.length_bucket: true`) — sorts `8×B` pools by total length before slicing tightly-packed batches, slashing `<pad>` waste and keeping VRAM far under 16 GB.
- **Undamped Recurrence** (`infiloop_init_beta: 0.65`, `contraction_w: 0.001`, `exit_kl_weight: 0.01`, `label_smoothing: 0.02`, `enc_mlm_w: 0.15`).
- **Train-Only General-Domain Urdu Filtering** (`exclude_religious_ur: true` on `opus_en_ur` train split only; **validation untouched** for 100% apples-to-apples comparisons).

---

## Experimental Results (Quadro RTX 5000 Max-Q, 16 GB VRAM, FP16)

> **Direction legend:** **`↓`** = lower is better | **`↑`** = higher is better

### 1. 5-Stage Experiment Progression (Pure-NLP Tasks + Auto-MLM, Zero Math)

| Experiment | Arch (Phys / Eff Params) | Eff. Layers (`T_eval`) | Suite | Innovations | Tokens (`↑`) | Val Loss (`↓`) | Val PPL (`↓`) | Tok Acc (`↑`) | MLM Acc (`↑`) | BLEU-4 (`↑`) | ROUGE-L (`↑`) | Depth Gain `T1→best` (`↑`) | Peak VRAM (`↓`) | FP16 Ovf / NaN (`↓`) |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline** ([`multitask_16gb.yaml`](configs/multitask_16gb.yaml)) | `d=512`, 2 core (50.6M / 129.3M) | 14+14 = 28L (`T=6`) | 6-task | Cosine, damped | 3.81M | 5.8814 | 358.31 | 17.81% | 19.94% | 1.07 | 10.26 | +0.0051 | 8.83 GiB | **0 / 0** (`16384`) |
| **V2-A** ([`exp_v2_looplora_core52.yaml`](configs/exp_v2_looplora_core52.yaml)) | `d=512`, 4 core (66.9M / 224.3M) | 26+26 = 52L (`T=6`) | 6-task | LoopLoRA + WSD + ProgDepth + Bucket | 8.34M | 4.7358 | 113.95 | 31.61% | 21.20% | 4.92 | 19.62 | +0.0496 | **7.69 GiB** | **0 / 0** (`65536`) |
| **V2-B** ([`exp_v2_looplora_d768.yaml`](configs/exp_v2_looplora_d768.yaml)) | `d=768`, 3 core (114.1M / 461.1M) | 26+26 = 52L (`T=8`) | 6-task | LoopLoRA + WSD + ProgDepth + Bucket | 8.34M | 4.8484 | 127.53 | 29.24% | 22.04% | 2.81 | 17.14 | +0.0525 | 9.19 GiB | **0 / 0** (`65536`) |
| **V3 Mega (10k)** ([`prod_v3_d768_mega.yaml`](configs/prod_v3_d768_mega.yaml)) | `d=768`, 3 core (114.1M / 362.0M) | 20+20 = 40L (`T=6`) | 8-task\* | Resumed V2-B + 5.94M Corpus + `B=48` + WSD | 33.82M | 3.7910 | 44.30 | 39.28% | 22.34% | **9.53** | 26.43 | +0.0419 | 13.01 GiB | 4 / **0** (`16384`) |
| **V4 Mega 20K ★** ([`prod_v4_d768_20k.yaml`](configs/prod_v4_d768_20k.yaml)) | `d=768`, 3 core (114.1M / 362.0M) | 20+20 = 40L (`T=6`) | **8-task\*** | **Resumed V3 + WSD `3.5e-4` (10k→20k)** | **76.38M** | **3.3915** | **29.71** | **44.24%** | **25.05%** | 9.36 *(pk 10.97)* | **27.17** *(pk 27.35)* | **+0.0670** | 13.04 GiB | 8 / **0** (`16384`) |

> **\*Evaluation Split Transparency:** `Baseline`, `V2-A`, and `V2-B` share the exact same 6-task validation mixture (`26,557` eval tokens/config in depth sweeps). `V3 Mega` and `V4 Mega 20K` evaluate on the expanded **8-task pure-NLP mixture** (`55,651` eval tokens/config), which adds `FR→EN` (OPUS-100), `EN→AR` (News Commentary), and `CNN/DailyMail` news summarization.
> **Urdu Domain Note:** `Helsinki-NLP/opus-100 en-ur` contains a substantial share of scriptural/religious sentences. Even with train-only regex filtering (`exclude_religious_ur: true`), words like `"sky"` still skew some `EN→UR` generations toward religious phrasing.

### 2. V4 Mega 20K Resumed Training Trajectory (`step 10,000 → 20,000`, `895,616` total samples, `76.38M` total tokens, `13.04 GiB` peak VRAM)

| Step | Tokens (`↑`) | Val Loss (`↓`) | Val PPL (`↓`) | Tok Acc (`↑`) | MLM Acc (`↑`) | BLEU-4 (`↑`) | ROUGE-L (`↑`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11,000 | 38.07M | 3.8745 | 48.16 | 38.36% | 19.72% | 9.18 | 23.33 |
| 12,000 | 42.35M | 3.8307 | 46.10 | 38.71% | 21.36% | 9.32 | 26.05 |
| 13,000 | 46.61M | 3.7722 | 43.47 | 39.22% | 21.84% | 9.71 | 25.37 |
| 14,000 | 50.84M | 3.7234 | 41.40 | 39.77% | 21.07% | **10.97** | 26.38 |
| 15,000 | 55.09M | 3.6973 | 40.34 | 40.59% | 20.75% | 10.30 | 25.91 |
| 16,000 | 59.36M | 3.6444 | 38.26 | 40.94% | 23.29% | 9.63 | 25.11 |
| 17,000 | 63.62M | 3.5790 | 35.84 | 41.85% | 22.68% | 9.30 | 24.56 |
| 18,000 | 67.86M | 3.4862 | 32.66 | 43.02% | 24.83% | 10.08 | 23.69 |
| 19,000 | 72.11M | 3.4154 | 30.43 | 43.92% | 24.17% | 9.91 | **27.35** |
| **20,000 (`best.pt`)** | **76.38M** | **3.3915** | **29.71** | **44.24%** | **25.05%** | 9.36 | 27.17 |

### Key Scientific Takeaways
1. **12.06× lower perplexity (`358.31 → 29.71`), 2.48× higher Token Accuracy (`17.81% → 44.24%`), and 2.65× higher ROUGE-L (`10.26 → 27.17`) on one 16 GB GPU**: Continuing the resumed `40L d=768 + LoopLoRA` model from `10k → 20k` steps (`33.82M → 76.38M` tokens) dropped Val Loss another **`−0.40 nats`** (`3.7910 → 3.3915`, **`3.3567` / `28.7 PPL` at `T=4`**!) with **0 NaN losses** across all 20,000 cumulative steps and only **8 benign FP16 skips** total (`4` in V3 + `4` in V4, `13.04 GiB` peak VRAM).
2. **Data-capacity matching (Chinchilla effect)**: At `8.34M` tokens, `66.9M` physical params (**V2-A**) beat `114.1M` (**V2-B**) on CE/BLEU/ROUGE-L (`4.74` vs `4.85`), while **V2-B** held stronger deep-loop robustness. Once fed **`33.82M → 76.38M` tokens** across V3 and V4, the wider `d=768` model scaled monotonically downward with **zero signs of saturation**!
3. **13.1× stronger loop-depth gain**: Breaking weight-tying rigidity with `StepLoRAAdapter` + undamped recurrence raised `T=1 → best` loss gain from **`+0.0051` (Baseline)** to **`+0.0496` (V2-A)**, **`+0.0525` (V2-B)**, **`+0.0419` (V3 10k)**, and **`+0.0670` (V4 20k)**!
4. **Standalone 8-Task Inference Highlights (`V4 Mega 20K`, `step 20,000`, `T=(6,6)`, `448.8 ms/item`)**:
   - **`DE→EN`**: *"Guten Morgen, wie geht es dir heute?"* → **`"- Good morning, how are you today?"`** *(exact translation!)*
   - **`FR→EN`**: *"Bonjour, comment allez-vous aujourd'hui ?"* → `"- Bonjour, how are you today?"`
   - **`EN→AR`**: *"The United Nations announced a new initiative to support education across the region."* → `"وعلّم الأمم المتحدة عن مبادرة جديدة لت support education عبر المنطقة."` *(got UN + new initiative + across the region)*
   - **`NEWS SUM`**: *"Officials announced today that renewable energy generated more than half..."* → `"New energy generated more than half of the country's electricity .\nThe electricity generated more likely to be seen in the spring season ."`
   - **`SAMSum`**: *"Anna: Hey Mark, are we still meeting for coffee at 4 pm? Mark: Yes, see you at the corner cafe!"* → `"Mark, Mark and Mark are meeting at 4 pm."`
   - **`COMPLETE`**: *"The European Space Agency launched a new satellite to study the Earth's atmosphere and"* → `"the Earth. The satellite 's atmosphere was launched in the United States ."`
   - **`EN→UR`**: *"The weather is very pleasant today and the sky is clear."* → `"جس دن آسمان پھٹ جائے گا اور آسمان قائم ہو جائے"` *(still skewed by religious phrasing in OPUS-100 `en-ur`)*
   - **`MLM`**: *"The quick `<mask>` fox jumps over the lazy `<mask>` in the park."* → `"The quick iv jumps over the lazy ence in the park."`

### 3. Loop-Depth Sweep — V4 Mega 20K (`55,651` Eval Tokens/Config, 8-Task Val Set)

| `(Enc, Dec)` | Eff. Layers | Eff. Params | **Val Loss (`↓`)** | **Val PPL (`↓`)** | **Tok Acc (`↑`)** | Latency (`↓`) | Throughput (`↑`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `(1, 1)` | 5+5L | 114.1M | 3.4236 | 30.68 | 43.42% | 185.6 ms | 24,993 tok/s |
| `(2, 2)` | 8+8L | 163.7M | 3.3627 | 28.87 | 44.53% | 229.6 ms | 20,200 tok/s |
| **`(4, 4)`** *(best sym)* | 14+14L | 262.8M | **3.3567** | **28.69** | **44.61%** | 377.2 ms | 12,296 tok/s |
| `(6, 6)` *(train max)* | 20+20L | 362.0M | 3.3670 | 28.99 | 44.39% | 528.0 ms | 8,783 tok/s |
| `(8, 8)` | 26+26L | 461.1M | 3.4127 | 30.35 | 43.89% | 679.0 ms | 6,830 tok/s |
| `(12, 12)` | 38+38L | 659.4M | 3.7753 | 43.61 | 39.06% | 983.4 ms | 4,716 tok/s |
| `(2, 6)` *(asym)* | 8+20L | 277.0M | 3.3668 | 28.98 | 44.38% | 413.5 ms | 11,215 tok/s |
| **`(6, 2)`** *(asym)* | 20+8L | 248.7M | **3.3627** | **28.87** | 44.53% | 359.0 ms | 12,919 tok/s |
| `(12, 6)` *(asym)* | 38+20L | 489.4M | 3.4264 | 30.77 | 43.49% | 727.6 ms | 6,374 tok/s |
| `(6, 12)` *(asym)* | 20+38L | 531.9M | 3.6629 | 38.97 | 40.53% | 816.0 ms | 5,684 tok/s |

### 4. Prior 6-Task Loop-Depth Sweep (`26,557` Eval Tokens/Config, V2-A vs V2-B)

| `(Enc, Dec)` | V2-A Eff. Layers | **V2-A Val Loss (`↓`)** | **V2-A Acc (`↑`)** | V2-B Eff. Layers | **V2-B Val Loss (`↓`)** | **V2-B Acc (`↑`)** |
|---|---|---:|---:|---|---:|---:|
| `(1, 1)` | 6+6L | 4.7886 | 30.65% | 5+5L | 4.9107 | 28.04% |
| `(2, 2)` | 10+10L | 4.7484 | **31.35%** | 8+8L | 4.8719 | 28.98% |
| `(4, 4)` | 18+18L | **4.7390** *(best sym)* | 31.31% | 14+14L | 4.8589 | 29.16% |
| `(6, 6)` | 26+26L | 4.7431 | 31.31% | 20+20L | **4.8582** *(best sym)* | 29.18% |
| `(8, 8)` | 34+34L | 4.7593 | 31.08% | 26+26L | 4.8606 | **29.31%** |
| `(12, 12)` | 50+50L | 4.8561 | 30.40% | 38+38L | 4.8852 | 29.00% |
| `(16, 16)` | 66+66L | 5.1279 | 27.56% | 50+50L | 4.9689 | 27.83% |
| **`(2, 6)`** *(asym)* | 10+26L | 4.7432 | 31.36% | 8+20L | **4.8575** *(best overall)* | **29.33%** |
| `(6, 2)` *(asym)* | 26+10L | 4.7487 | **31.38%** | 20+8L | 4.8727 | 28.90% |
| `(12, 6)` *(asym)* | 50+26L | 4.7591 | 31.25% | 38+20L | 4.8697 | 29.14% |
| `(6, 12)` *(asym)* | 26+50L | 4.8414 | 30.32% | 20+38L | 4.8744 | 29.01% |

### 5. Hardware VRAM Headroom (All Configs Profiled on RTX 5000 16 GB FP16)

| Config | Physical Params | Effective Params | Eff. Layers (Enc/Dec) | Batch × (Src+Tgt) | Peak VRAM (`↓`) | Free Headroom (`↑`) |
|---|---:|---:|---:|---:|---:|---:|
| [`configs/exp_v2_looplora_core52.yaml`](configs/exp_v2_looplora_core52.yaml) *(V2-A)* | 66.9M | 224.3M | 26 / 26 | 32 × (128+128) | **7.69 GiB** | **8.31 GiB** |
| [`configs/multitask_16gb.yaml`](configs/multitask_16gb.yaml) *(Baseline)* | 50.6M | 129.3M | 14 / 14 | 32 × (128+128) | 8.83 GiB | 7.17 GiB |
| [`configs/exp_v2_looplora_d768.yaml`](configs/exp_v2_looplora_d768.yaml) *(V2-B)* | 114.1M | 461.1M | 26 / 26 | 32 × (128+128) | 9.19 GiB | 6.81 GiB |
| [`configs/base_16gb_wmt14.yaml`](configs/base_16gb_wmt14.yaml) | 50.6M | 129.3M | 14 / 14 | 32 × (192+192) | 12.79 GiB | 3.21 GiB |
| [`configs/prod_v3_d768_mega.yaml`](configs/prod_v3_d768_mega.yaml) *(V3 10k)* | 114.1M | 362.0M | 20 / 20 | **48** × (128+128) | 13.01 GiB | 2.99 GiB |
| [`configs/prod_v4_d768_20k.yaml`](configs/prod_v4_d768_20k.yaml) *(V4 20k ★)* | 114.1M | 362.0M | 20 / 20 | **48** × (128+128) | 13.04 GiB | 2.96 GiB |

---

## Diagnostic Plots (Auto-Generated Live as `.jpg`)

### 5-Stage Experiment Progression (`Baseline → V2-A → V2-B → V3 10k → V4 20k`)
![Experiment Progression Comparison](docs/assets/07_experiment_comparison.jpg)

### Flagship Run — V4 Mega 20K (`40L d=768 + LoopLoRA + WSD`, 8 Pure-NLP Tasks, `76.38M` tok, `val_loss=3.3915`, `ppl=29.71`, `BLEU=9.36 / pk 10.97`, `ROUGE-L=27.17`)
![Loss, Perplexity & Learning Rate](docs/assets/01_loss_and_perplexity.jpg)
![Token Accuracy & Generation Quality](docs/assets/02_quality_and_generation.jpg)
![Recurrent Loop Dynamics & Novelty Telemetry](docs/assets/03_loop_dynamics_and_novelties.jpg)
![FP16 Numerical Health & System Performance](docs/assets/04_fp16_health_and_system.jpg)
![V4 Mega 20K Loop-Depth Scaling & Asymmetric Enc/Dec Sweep](docs/assets/05_loop_depth_sweep.jpg)
![V4 Mega 20K Inferred Input / Output Text Samples](docs/assets/06_inference_samples.jpg)

### Prior Depth Extrapolation — V2-B (`52L d=768 + LoopLoRA + WSD`, `100` Eff. Layers @ `T=16`)
![V2-B Loop-Depth Scaling & Asymmetric Enc/Dec Sweep](docs/assets/08_v2b_d768_depth_sweep.jpg)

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

# 1. Run full test suite (36 tests, includes CUDA FP16 stress, MLM, Urdu/Arabic BPE & VRAM checks)
& $PY -m pytest -v

# 2. Download all 8 pure-NLP datasets into datasets/ and build the 32k 4-lang BPE tokenizer (<mask>=4)
& $PY -m looped_seq2seq.cli download-dataset --config configs/prod_v3_d768_mega.yaml

# 3. Profile live GPU VRAM & throughput before training
& $PY -m looped_seq2seq.cli profile-vram --config configs/prod_v3_d768_mega.yaml

# 4. Launch resumable 8-task pure-NLP + auto-MLM training (logs, checkpoints & live JPGs in outputs/)
& $PY -m looped_seq2seq.cli train --config configs/prod_v3_d768_mega.yaml --resume auto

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
- `datasets/` — local Arrow datasets (`opus100_en_ur/`, `opus100_ar_en/`, `news_commentary_ar_en/`, `opus100_de_en/`, `opus100_en_fr/`, `wikitext103/`, `cnn_dailymail/`, `samsum/`), `nlp_bpe_32k.json`, & `.hf_cache/`.
- `outputs/` — per-run logs (`train.log`, `inference.log`), `metrics.jsonl`, `depth_sweep.json`, `samples_*.jsonl`, `tokenizer.json`, TensorBoard (`tb/`), atomic `checkpoints/`, and live `plots/*.jpg`.

### Included Configs
- [`configs/prod_v4_d768_20k.yaml`](configs/prod_v4_d768_20k.yaml) — **best overall (V4 Mega 20K ★)**: continued `d=768` (`step 10k → 20k`, `76.38M` tok, `val_loss=3.3915`, `ppl=29.71`, `tok_acc=44.24%`, `13.04 GiB` VRAM)
- [`configs/prod_v3_d768_mega.yaml`](configs/prod_v3_d768_mega.yaml) — V3 10k stage: resumed `d=768` (`114.1M` phys / `362.0M` eff @ optimum `T=6,6`), **8 pure-NLP tasks + auto-MLM**, `batch=48` (`13.01 GiB` VRAM)
- [`configs/prod_v3_opt_d768.yaml`](configs/prod_v3_opt_d768.yaml) — 6-task optimum-depth `d=768` (`T=6,6`, `batch=48`)
- [`configs/prod_v3_opt_d512.yaml`](configs/prod_v3_opt_d512.yaml) — 6-task optimum-depth `d=512` (`T=4,4`, `batch=64`)
- [`configs/exp_v2_looplora_core52.yaml`](configs/exp_v2_looplora_core52.yaml) — 6-task winner (V2-A): `52L d=512`, `LoopLoRA (r=16)`, `WSD`, `progressive_depth`, `length_bucket` (`7.69 GiB` VRAM)
- [`configs/exp_v2_looplora_d768.yaml`](configs/exp_v2_looplora_d768.yaml) — 6-task wide+deep (V2-B): `52L d=768`, `114.1M` phys / `461.1M` eff, `LoopLoRA`, `WSD`, `progressive_depth`, `length_bucket` (`9.19 GiB` VRAM)
- [`configs/multitask_16gb.yaml`](configs/multitask_16gb.yaml) — 6-task pure-NLP baseline (`28L d=512`, Cosine)
- [`configs/opus100_de_en_16gb.yaml`](configs/opus100_de_en_16gb.yaml) — local 1M-pair German→English
- [`configs/base_16gb_wmt14.yaml`](configs/base_16gb_wmt14.yaml) — streaming 4.5M-pair WMT14 DE→EN
- [`configs/base_16gb_c4_denoise.yaml`](configs/base_16gb_c4_denoise.yaml) — streaming C4 English T5-style span corruption
- [`configs/large_16gb_opus100.yaml`](configs/large_16gb_opus100.yaml) — larger 96.8M physical / 262.1M effective parameter model
- [`configs/smoke_reasoning.yaml`](configs/smoke_reasoning.yaml) — zero-network synthetic benchmark (unit tests only)
