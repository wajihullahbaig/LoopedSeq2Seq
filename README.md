# LoopedSeq2Seq

**Dual-Looped Sequence-to-Sequence Transformer with Grouped-Query Attention (GQA) in Pure PyTorch**

![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C?logo=pytorch&logoColor=white)
![Attention](https://img.shields.io/badge/Attention-GQA%2018Q%2F3KV-4F46E5)
![Precision](https://img.shields.io/badge/Precision-FP16%20Safe-059669)
![GPU](https://img.shields.io/badge/VRAM-16%20GB%20RTX%205000-2563EB)
![Tests](https://img.shields.io/badge/Tests-38%2F38%20Passing-16A34A)
![Tasks](https://img.shields.io/badge/Tasks-9%20Pure%20NLP%20%2B%20Instruct%20%2B%20MLM-0D9488)

A clean, modular, strictly-typed **Dual-Looped Encoder–Decoder Transformer** built from scratch in pure PyTorch with **Grouped-Query Attention (GQA)** following Sebastian Raschka's [`rasbt/LLMs-from-scratch` (`ch04/04_gqa`)](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/04_gqa/README.md). Both the encoder and decoder iterate a weight-shared recurrent core across latent thought steps—scaling **204.5M physical parameters** to **662.5M effective parameters (20 + 20 = 40 effective layers)** on a single **16 GB Quadro RTX 5000** in **FP16** with zero NaNs, clean modern non-religious multilingual corpora, instruction tuning, auto-enabled MLM, full checkpoint resumability, and live `.jpg` telemetry plots.

---

## Architecture Diagrams

### 1. Dual-Looped GQA Encoder–Decoder Architecture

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

    subgraph S_ENC["Looped Encoder  ·  20 Eff. Layers @ T=6"]
        direction TB
        EP["Prelude (1 Block, GQA 18Q/3KV)"]:::enc
        EC["Shared Core (3 Blocks × T_enc) + LoopLoRA"]:::encCore
        ECO["Coda (1 Block) + Zero-Safe RMSNorm"]:::enc
        EP ==> EC ==> ECO
    end

    subgraph S_MEM["Memory Bank  ·  Cross-Depth Router"]
        direction TB
        M0["Surface (post-prelude)"]:::bank
        M1["Mid (t = T_enc / 2)"]:::bank
        M2["Deep (post-coda)"]:::bank
        RTR{{"CrossDepthMemoryRouter\nFP32 Softmax Blend"}}:::bank
        M0 --> RTR
        M1 --> RTR
        M2 --> RTR
    end

    subgraph S_DEC["Looped Decoder  ·  20 Eff. Layers @ T=6"]
        direction TB
        DP["Prelude (1 Block, GQA 18Q/3KV)"]:::dec
        DC["Shared Core (3 Blocks × T_dec) + LoopLoRA"]:::decCore
        DCO["Coda (1 Block) + Final RMSNorm"]:::dec
        DP ==> DC ==> DCO
    end

    subgraph S_OBJ["FP32 Streaming Objective"]
        direction TB
        LM["Tied LM Head (Soft-Capped FP32)"]:::obj
        OURO["Ouro Weighted CE + KL(p ‖ U)"]:::obj
        CON["Contraction Loss + Encoder MLM"]:::obj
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

### 2. Clean 9-Source Pure-NLP + Instruction + MLM Pipeline

```mermaid
flowchart LR
    classDef data fill:#CCFBF1,stroke:#0D9488,stroke-width:1.8px,color:#134E4A
    classDef guard fill:#FEF3C7,stroke:#D97706,stroke-width:2px,color:#78350F
    classDef engine fill:#EEF2FF,stroke:#4F46E5,stroke-width:2.2px,color:#1E1B4B
    classDef out fill:#DCFCE7,stroke:#16A34A,stroke-width:1.8px,color:#14532D

    subgraph S_DATA["datasets/  (Clean Modern NLP · Zero Math · Zero Religious Urdu)"]
        direction TB
        D1["Modern EN→UR · 49.6K (14%)\nGlobalVoices+TED+QED+Sub+Tatoeba"]:::data
        D2["OPUS EN→AR · 1.0M (11%) + News · 81K (8%)"]:::data
        D3["OPUS DE→EN · 1.0M (11%) + FR→EN · 1.0M (11%)"]:::data
        D4["WikiText-103 Completion · 1.8M (11%)"]:::data
        D5["CNN/DailyMail · 287K (9%) + SAMSum · 14.7K (6%)"]:::data
        D6["Instruct NLP · 35.2K (11%)\nDolly + Alpaca-Clean + Handcrafted"]:::data
        D7["Auto-MLM · (8%)"]:::data
    end

    subgraph S_RUN["FP16 Engine  ·  RTX 5000 16 GB"]
        direction TB
        PRE["GQA 18Q/3KV · d=1152 · d_ff=3072\n32k BPE (&lt;mask&gt;=4) · Length Bucket"]:::guard
        AMP["FP16 Autocast + Zero-Safe RMSNorm\nWSD + Progressive Depth + LoopLoRA"]:::engine
        PRE ==> AMP
    end

    subgraph S_SAVE["outputs/v5_gqa_d1152_40k/"]
        direction TB
        CK["Atomic Checkpoints\nbest / step / last_healthy"]:::out
        JPG["6 Live JPG Plots (RTL Urdu/Arabic)\n+ depth_sweep.json + Inference"]:::out
    end

    D1 & D2 & D3 & D4 & D5 & D6 & D7 ==> AMP
    AMP ==> CK & JPG

    style S_DATA fill:#F8FAFC,stroke:#14B8A6,stroke-width:2px,color:#134E4A
    style S_RUN fill:#F8FAFC,stroke:#6366F1,stroke-width:2px,color:#1E1B4B
    style S_SAVE fill:#F8FAFC,stroke:#22C55E,stroke-width:2px,color:#14532D
```

---

## Core Architecture & Design Highlights

- **Grouped-Query Attention (GQA `18Q / 3KV`, 6:1)** — Shared KV heads across query groups (`n_kv_heads=3`, `n_heads=18`, `head_dim=64`) with unexpanded KV caches for **6× smaller KV cache & cross-attention projection memory**, enabling a **`d=1152, d_ff=3072`** model inside 16 GB VRAM.
- **Dual-Looped Recurrence (Prelude → Shared Core × `T` → Coda)** — Sandwich RMSNorm, QK-Norm, RoPE, SwiGLU FFN, Huginn `InputInjectionAdapter`, RLD sinusoidal `RecurrentDepthModulator`, `InfiLoopResidual` (`beta=0.65`), soft L2 update clipping, and Ouro `AdaptiveExitGate` with truncated BPTT (`bptt_steps=3`).
- **Three Toggleable Dual-Looped Novelties:**
  1. `CrossDepthMemoryRouter` — FP32 softmax blend over `(surface, mid, deep)` encoder memories (held 100% Surface during `T=2` warm-up, then smoothly converged to **100% Deep** by `step 30,000`).
  2. `StepLoRAAdapter` (`use_loop_lora`, `r=16`) — zero-initialized step-indexed low-rank adapters breaking strict weight-tying rigidity across loop iterations.
  3. Contractive trajectory regularization (`trajectory_contraction_weight=0.001`).
- **FP16 Safety:** zero-vector `RMSNorm` backward guard, non-pad BOS (`1`), `cache_enabled=False` autocast + `torch.clear_autocast_cache()`, FP32 streaming CE/KL/MLM/soft-cap logits, boolean SDPA masks, FP32 AdamW (`eps=1e-6`), and `NumericalGuard` (`GradScaler` + circuit breaker).

---

## Training Results — `v5_gqa_d1152_40k` (40,000 Steps From Scratch)

> **Direction legend:** **`↓`** = lower is better | **`↑`** = higher is better

| Metric | Value (`T=6` eval) | Best Across Sweep / Training |
|---|---:|---:|
| **Architecture** | `d=1152`, `GQA 18Q/3KV`, `d_ff=3072`, 3 core (`20+20 = 40L`) | — |
| **Params (Phys / Eff)** | `204,496,904` / `662,526,344` | — |
| **Budget** | `40,000` steps · `1,599,320` samples · **`131.98M` tokens** | `17h19m58s` |
| **Val Loss (`↓`)** | **`3.3868`** | **`3.2737`** @ `T=(4,4)` |
| **Val PPL (`↓`)** | **`29.57`** | **`26.41`** @ `T=(4,4)` |
| **Token Accuracy (`↑`)** | **`46.26%`** | **`48.15%`** @ `T=(4,4)` |
| **MLM Accuracy (`↑`)** | `22.50%` | **`23.39%`** @ `step 39k` |
| **BLEU-4 (`↑`)** | `9.83` | **`10.85`** @ `step 39k` |
| **ROUGE-L (`↑`)** | **`32.24`** | **`34.67`** peak |
| **Loop-Depth Gain `T1→T4` (`↑`)** | **`+0.1492`** nats | `3.4229 → 3.2737` |
| **Peak VRAM (`↓`)** | **`13.49 GiB`** alloc (`16.00 GiB` card) | `0` OOMs |
| **FP16 Health (`↓`)** | **`0` NaN losses** · `17` benign `GradScaler` skips | `last_scale=8192` |

### Training Milestones

| Step | Tokens (`↑`) | Val Loss (`↓`) | Val PPL (`↓`) | Tok Acc (`↑`) | MLM Acc (`↑`) | BLEU-4 (`↑`) | ROUGE-L (`↑`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 3.28M | 6.2891 | 538.66 | 14.56% | 10.59% | 0.27 | 11.57 |
| 4,000 | 13.18M | 5.1868 | 178.90 | 23.74% | 15.97% | 0.45 | 13.41 |
| 8,000 | 26.34M | 4.5779 | 97.31 | 31.90% | 18.15% | 2.48 | 17.99 |
| 12,000 | 39.50M | 4.2229 | 68.23 | 35.88% | 18.46% | 4.62 | 25.60 |
| 16,000 | 52.72M | 4.1380 | 62.68 | 37.10% | 18.91% | 7.53 | 26.49 |
| 20,000 | 65.93M | 3.9113 | 49.97 | 39.67% | 21.71% | 5.68 | 25.66 |
| 24,000 | 79.12M | 3.8681 | 47.85 | 40.21% | 19.44% | 9.08 | 27.93 |
| 28,000 | 92.30M | 3.7939 | 44.43 | 40.98% | 20.27% | 7.92 | 29.01 |
| 32,000 | 105.51M | 3.7567 | 42.81 | 41.31% | 19.76% | 8.37 | 27.99 |
| 36,000 | 118.75M | 3.5731 | 35.63 | 43.93% | 19.91% | 9.87 | 32.83 |
| 38,000 | 125.37M | 3.4457 | 31.37 | 45.53% | 22.79% | 10.06 | 30.65 |
| 39,000 | 128.69M | 3.4032 | 30.06 | 46.12% | **23.39%** | **10.85** | **33.93** |
| **40,000 (`best.pt`)** | **131.98M** | **3.3868** | **29.57** | **46.26%** | 22.50% | 9.83 | 32.24 |

### Loop-Depth Sweep (`42,953` Eval Tokens/Config, `step 40,000`)

| `(Enc, Dec)` | Eff. Layers | **Val Loss (`↓`)** | **Val PPL (`↓`)** | **Tok Acc (`↑`)** | Latency (`↓`) | Throughput (`↑`) |
|---|---|---:|---:|---:|---:|---:|
| `(1, 1)` | 5+5L | 3.4229 | 30.66 | 45.56% | 732.9 ms | 4,884 tok/s |
| `(2, 2)` | 8+8L | 3.2947 | 26.97 | 47.82% | 1,083.1 ms | 3,305 tok/s |
| **`(4, 4)`** *(best sym)* | 14+14L | **3.2737** | **26.41** | **48.15%** | 1,818.7 ms | 1,968 tok/s |
| `(6, 6)` *(train max)* | 20+20L | 3.3153 | 27.53 | 47.36% | 2,553.5 ms | 1,402 tok/s |
| `(8, 8)` | 26+26L | 3.5343 | 34.27 | 44.28% | 3,287.2 ms | 1,089 tok/s |
| `(12, 12)` | 38+38L | 3.7991 | 44.66 | 42.11% | 4,755.3 ms | 753 tok/s |
| `(2, 6)` *(asym)* | 8+20L | 3.3157 | 27.54 | 47.38% | 1,927.1 ms | 1,857 tok/s |
| **`(6, 2)`** *(asym)* | 20+8L | **3.2946** | **26.97** | **47.88%** | 1,708.3 ms | 2,095 tok/s |
| `(12, 6)` *(asym)* | 38+20L | 3.3217 | 27.71 | 47.30% | 3,487.4 ms | 1,026 tok/s |
| `(6, 12)` *(asym)* | 20+38L | 3.7891 | 44.22 | 42.16% | 3,817.4 ms | 938 tok/s |

### Standalone 9-Task Inference (`step 40,000`, `T=(6,6)`, `606.1 ms/item`)

| Task | Prompt | Output |
|---|---|---|
| **`EN→UR`** | The weather is very pleasant today and the sky is clear. | **`آج کی موسم بہت تیز ہے اور آسمان واضح ہے.`** *(modern everyday Urdu — zero religious text)* |
| **`EN→AR`** | The United Nations announced a new initiative to support education across the region. | **`وأضاف أن الأمم المتحدة وردت على المبادرة الجديدة لدعم التعليم عبر المنطقة.`** |
| **`DE→EN`** | Guten Morgen, wie geht es dir heute? | **`Good morning, how are you?`** |
| **`FR→EN`** | Bonjour, comment allez-vous aujourd'hui ? | **`Hello, how are you today?`** |
| **`COMPLETE`** | The European Space Agency launched a new satellite to study the Earth's atmosphere and | `the Earth 's atmosphere. The satellite was developed by the European Space Agency .` |
| **`NEWS SUM`** | Officials announced today that renewable energy generated more than half... | `Temperatures to be used in the U.S. and South Africa .` / `The energy generated more than half of country's electricity during spring season .` |
| **`SAMSum`** | Anna: Hey Mark, are we still meeting for coffee at 4 pm? Mark: Yes, see you at the corner cafe! | **`Anna and Mark are meeting at the corner cafe.`** |
| **`INSTRUCT`** | Rewrite this sentence more politely: Send me the report right now. | `"I have completed the report."` |
| **`MLM`** | The quick `<mask>` fox jumps over the lazy `<mask>` in the park. | `The quick ion fox jumps over the lazy ions in the park.` |

---

## Diagnostic Plots (Auto-Generated Live as `.jpg`)

![Loss, Perplexity & Learning Rate](docs/assets/01_loss_and_perplexity.jpg)
![Token Accuracy & Generation Quality](docs/assets/02_quality_and_generation.jpg)
![Recurrent Loop Dynamics & Novelty Telemetry](docs/assets/03_loop_dynamics_and_novelties.jpg)
![FP16 Numerical Health & System Performance](docs/assets/04_fp16_health_and_system.jpg)
![Loop-Depth Scaling & Asymmetric Enc/Dec Sweep](docs/assets/05_loop_depth_sweep.jpg)
![Inferred Input / Output Text Samples](docs/assets/06_inference_samples.jpg)

---

## Quickstart

```powershell
$env:PYTHONPATH = "c:\Users\Precision\Onus\GitHub\LoopedSeq2Seq\src"
$PY = "C:\Users\Precision\anaconda3\envs\gpt2\python.exe"

# 1. Run full test suite (38 tests, includes GQA/MQA/KV-cache, FP16 stress, MLM, & RTL plots)
& $PY -m pytest -v

# 2. Profile live GPU VRAM & throughput before training
& $PY -m looped_seq2seq.cli profile-vram --config configs/v5_gqa_d1152_40k.yaml

# 3. Train (resumable with --resume auto; logs, checkpoints & live JPGs in outputs/)
& $PY -m looped_seq2seq.cli train --config configs/v5_gqa_d1152_40k.yaml --resume auto

# 4. Sweep symmetric & asymmetric encoder/decoder loop depths -> 05_loop_depth_sweep.jpg
& $PY -m looped_seq2seq.cli eval-depths `
  --config configs/v5_gqa_d1152_40k.yaml `
  --checkpoint outputs/v5_gqa_d1152_40k/checkpoints/best.pt `
  --loops 1 2 4 6 8 12

# 5. Standalone inference (try --enc-loops 4 --dec-loops 4 for best symmetric quality)
& $PY -m looped_seq2seq.cli generate `
  --checkpoint outputs/v5_gqa_d1152_40k/checkpoints/best.pt `
  --text "translate English to Urdu: The weather is very pleasant today and the sky is clear." `
  --enc-loops 4 --dec-loops 4

# 6. Re-render all 6 JPG charts on demand
& $PY -m looped_seq2seq.cli plot-metrics --run-dir outputs/v5_gqa_d1152_40k
```

### Local Directories (Gitignored)
- `datasets/` — `modern_en_ur/`, `opus100_ar_en/`, `news_commentary_ar_en/`, `opus100_de_en/`, `opus100_en_fr/`, `wikitext103/`, `cnn_dailymail/`, `samsum/`, `instruct_nlp/`, `nlp_bpe_32k.json`, & `.hf_cache/`.
- `outputs/` — per-run logs (`train.log`, `inference.log`), `metrics.jsonl`, `depth_sweep.json`, `samples_*.jsonl`, TensorBoard (`tb/`), atomic `checkpoints/`, and live `plots/*.jpg`.

### Key Config
- [`configs/v5_gqa_d1152_40k.yaml`](configs/v5_gqa_d1152_40k.yaml) — **GQA `18Q/3KV` (`d=1152`, `204.5M` phys / `662.5M` eff)**, 9 clean pure-NLP + instruction tasks + auto-MLM, `40,000` steps (`13.49 GiB` peak VRAM).
