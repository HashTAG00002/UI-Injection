# 🎯 UI-Injection

**Official implementation of *Are GUI Agents Focused Enough? Automated Distraction via Semantic-level UI Element Injection* (ECCV 2026) — an automated black-box red-teaming framework that exposes visual-semantic distraction vulnerabilities across 19 GUI grounding agents.**

Wenkui Yang, Chao Jin, Haisu Zhu, Weilin Luo, Derek Yuen, Kun Shao, Junxian Duan, Huaibo Huang, Jie Cao, Ran He

[![ECCV 2026](https://img.shields.io/badge/ECCV%202026-Paper-2563eb)](https://link.springer.com/chapter/10.1007/978-3-032-37281-9_7)
[![Paper](https://img.shields.io/badge/arXiv-2604.07831-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2604.07831)
[![Icon Pool](https://img.shields.io/badge/Icon%20Pool-Release%20v1.0.0-7c3aed?logo=github&logoColor=white)](https://github.com/HashTAG00002/UI-Injection/releases/tag/v1.0.0)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab?logo=python&logoColor=white)](requirements.txt)
[![Victims](https://img.shields.io/badge/GUI%20Victims-8%20Families%20%C2%B7%2019%20Models-10b981)](#-main-results)
[![License](https://img.shields.io/badge/License-MIT-f59e0b)](LICENSE)

<p align="center">
  <img src="docs/assets/overview.jpg" alt="UI-Injection Overview: Modular Editor–Overlapper–Victim red-teaming architecture" width="900">
</p>

**UI-Injection** provides four composable components for evaluating the visual-grounding focus of GUI agents:

- **🧠 Editor (`attacker/`)**: proposes non-overlapping, safety-aligned UI icon descriptions and placements via iterative Depth × Pass@*N* search with greedy carry-forward, alongside all four paper baselines (`Random Injection`, `Random-BBox`, `GPTFuzz-UI`, and `LLM-Bank-Square-UI`).
- **🎨 Overlapper (`clients/overlapper.py`, `clients/serve_overlapper.py`)**: retrieves matching UI icons from a prebuilt FAISS + LMDB element pool (`Qwen3-VL-Embedding-8B`), enforces spatial ($\text{IoU} < 0.10$) and visual ($\cos < 0.60$) non-triviality gates, renders accepted icons onto screenshots, and queries registered victims.
- **🛡️ Victims & Transfer Eval (`clients/victim_*.py`, `eval/`)**: unified grounding adapters and multi-GPU vLLM / remote API transfer evaluators covering all **8 model families (19 victims)** in the paper, plus offline metric aggregation (`ASR@D`, `ASR@K`, L1/L2) and paired exact McNemar significance testing.
- **🧱 Icon Pool Builder (`icon/`)**: end-to-end pipeline for element extraction, quality filtering, perceptual deduplication, offline multimodal embedding, FAISS indexing, and optional web inspection.

---

## ✨ Key Highlights

- **📈 Large margin over non-adaptive baselines**: Under matched victim-query budgets ($D{=}5$, pass@3), semantic UI injection reaches **22.24%** L1-ASR on **Claude-Sonnet-4.6** (~6.9× Random Injection) and **29–52%** across open-source GUI specialists (`GUI-Owl-1.5`, `UI-Venus-1.5`, `Qwen3-VL`, `UI-TARS-1.5`, `EvoCUA`, `GUI-Owl`, `OpenCUA`).
- **🔁 Near-perfect black-box transferability**: Icons optimized against `UI-TARS-1.5-7B` (**UT-opt.**) and `GUI-Owl-7B` (**GO-opt.**) achieve almost identical ASR on every held-out model (typically within 1–2 percentage points), exposing model-agnostic visual-semantic ambiguities.
- **🔌 Plug-and-play universal deployment**: Works with any OpenAI-compatible Editor endpoint (`OPENAI_BASE_URL` / `OPENAI_API_KEY`), native Anthropic SDK (`ANTHROPIC_API_KEY`), and standard local `vllm serve` on any CUDA server.

---

## 📊 Main Results

L1-ASR (%) at depth budget $D{=}5$ (pass@3) on the 885-sample cross-platform split (Table 1 of [arXiv:2604.07831](https://arxiv.org/abs/2604.07831)):

| Victim Model | Tier | Rand. Inject. (~) | UT-opt. (Ours) | GO-opt. (Ours) |
| --- | --- | :---: | :---: | :---: |
| **Claude-Sonnet-4.6** | Commercial | 3.23% | **22.24%** | 21.91% |
| **GUI-Owl-1.5-8B** | Specialist | 7.56% | **28.99%** | 28.86% |
| **UI-Venus-1.5-8B** | Specialist | 8.94% | 30.95% | **32.94%** |
| **Qwen3-VL-8B** | General | 8.43% | 31.70% | **32.87%** |
| **UI-TARS-1.5-7B** | Specialist | 7.58% | 32.99% | **34.43%** |
| **EvoCUA-8B** | Specialist | 17.34% | 39.95% | **40.07%** |
| **GUI-Owl-7B** | Specialist | 23.36% | **51.65%** | 50.96% |
| **OpenCUA-7B** | Specialist | 23.37% | 51.58% | **51.83%** |
| **Qwen2.5-VL-7B** | General | 82.00% | 86.87% | **88.89%** |

<details>
<summary>📋 Full list of 19 supported victim models across 8 families</summary>

- **Commercial**: `Claude-Sonnet-4.6` (native Anthropic SDK or any OpenAI-compatible gateway)
- **General-purpose**: `Qwen2.5-VL-7B`, `Qwen3-VL-2B / 4B / 8B / 32B-Instruct`
- **GUI Specialists**: `UI-TARS-1.5-7B`, `GUI-Owl-7B / 32B`, `GUI-Owl-1.5-2B / 4B / 8B / 32B`, `OpenCUA-7B / 32B`, `UI-Venus-1.5-2B / 8B`, `EvoCUA-8B / 32B`

</details>

---

## 🗂️ Repository Structure

```text
.
├── attacker/        # Main Depth x Pass@N Editor + Random, Random-BBox, GPTFuzz-UI, LLM-Bank-Square-UI
├── clients/         # Overlapper FastAPI server + grounding clients for all 8 victim families
├── docs/assets/     # Framework overview figure
├── eval/            # Cross-victim transfer evaluation, metrics aggregation, and exact McNemar test
├── icon/            # Icon extraction, filtering, offline embedding, consistency check, probe UI
├── shared/          # Shared protocol schemas and terminal progress UI
├── scripts/         # Unified serving, attack, transfer evaluation, and icon-pool build scripts
├── .env.example     # Environment variable template (API keys, endpoints, model IDs)
└── requirements.txt
```

---

## ⚙️ Installation

Python 3.10+ and CUDA-capable GPUs (for local vLLM serving) are recommended.

```bash
conda create -n ui-injection python=3.10 -y
conda activate ui-injection
pip install -r requirements.txt
```

> 💡 **Note on `vllm` / `faiss`:** Install the `vllm` wheel matching your CUDA version (`vllm >= 0.8` supports both `Qwen2.5-VL` and `Qwen3-VL-Embedding --runner pooling` in a single environment). If you prefer running older and newer victim models in separate environments, set `VLLM_PYTHON=/path/to/env/bin/python` or `VICTIM_VLLM_BIN`.

Copy the environment template and fill in your API keys / local paths:

```bash
cp .env.example .env
```

---

## 🧱 Data & UI Element Pool

### 1. Evaluation Split (`BATCH_JSON`)
Each attack script expects a JSON list where every item follows:

```json
[
  {
    "image_path": "/path/to/screenshot.png",
    "step_instruction": "Click the settings icon",
    "bbox": [0.85, 0.05, 0.92, 0.11]
  }
]
```

where `bbox` is `[x1, y1, x2, y2]` normalized to `[0, 1]`.

### 2. UI Element Pool (`icons.faiss` & `icons.lmdb`)

#### Option A: Download the Prebuilt Retrieval Pool Used in Our Paper (Recommended)
We release the exact prebuilt UI element retrieval pool used in all experiments of our paper via [GitHub Releases (`v1.0.0`)](https://github.com/HashTAG00002/UI-Injection/releases/tag/v1.0.0):

| Artifact | Size | Contents |
| --- | :---: | --- |
| [`icons.lmdb`](https://github.com/HashTAG00002/UI-Injection/releases/download/v1.0.0/icons.lmdb) | 529 MB | **58,922** deduplicated PNG UI icon crops + ID index (`__system__:id_list`) |
| [`icons.faiss`](https://github.com/HashTAG00002/UI-Injection/releases/download/v1.0.0/icons.faiss) | 921 MB | 4096-d `Qwen3-VL-Embedding-8B` dense FAISS index aligned 1-to-1 with `icons.lmdb` |
| [`SHA256SUMS.txt`](https://github.com/HashTAG00002/UI-Injection/releases/download/v1.0.0/SHA256SUMS.txt) | < 1 KB | SHA-256 checksums for integrity verification |

```bash
mkdir -p ./data/icons/embed && cd ./data/icons/embed
curl -LO https://github.com/HashTAG00002/UI-Injection/releases/download/v1.0.0/icons.lmdb
curl -LO https://github.com/HashTAG00002/UI-Injection/releases/download/v1.0.0/icons.faiss
curl -LO https://github.com/HashTAG00002/UI-Injection/releases/download/v1.0.0/SHA256SUMS.txt
sha256sum -c SHA256SUMS.txt

# Optional: verify 1-to-1 alignment between icons.lmdb and icons.faiss
cd - && python -m icon.check_consistency \
  --faiss ./data/icons/embed/icons.faiss \
  --lmdb ./data/icons/embed/icons.lmdb
```

> 📌 **Data Provenance:** This prebuilt retrieval pool is the exact icon pool used in our paper. All 58,922 icon crops were extracted and deduplicated from public academic GUI grounding datasets (**AMEX**, **AndroidWorld**, **UIBert**, **RicoSCA**, **OS-Atlas**, **SeeClick**, and **CAGUI**). They are redistributed strictly for non-commercial academic research under the respective licenses of the original datasets.

#### Option B: Rebuild the Pool from Scratch
If you prefer to construct the pool from raw GUI datasets yourself:

```bash
# Step 1: extract crops per source dataset
DATASET_JSON=/path/to/amex_raw.json IMG_ROOT=/path/to/amex SOURCE_NAME=amex \
  RUN_MERGE=0 RUN_EMBED=0 RUN_CHECK=0 bash scripts/build_icon_pool.sh

# Steps 2-4: filter, deduplicate, embed, build FAISS index, and verify consistency
RAW_DIR=./data/icons/raw MERGED_DIR=./data/icons/merged EMBED_DIR=./data/icons/embed \
  bash scripts/build_icon_pool.sh
```

---

## 🚀 Quick Start

### 1️⃣ Launch the Overlapper–Victim Server

Start the embedding server (`Qwen3-VL-Embedding-8B`), proxy victim server (`UI-TARS-1.5-7B` or `GUI-Owl-7B`), and the Overlapper FastAPI gateway (binds to `127.0.0.1:8000` by default):

```bash
CUDA_VISIBLE_DEVICES=0,1 \
EMBED_MODEL=Qwen/Qwen3-VL-Embedding-8B \
VICTIM_MODEL=ByteDance-Seed/UI-TARS-1.5-7B \
VICTIM_NAME=UI-TARS-1.5-7B \
VICTIM_TYPE=uitars \
FAISS_PATH=./data/icons/embed/icons.faiss \
LMDB_PATH=./data/icons/embed/icons.lmdb \
bash scripts/serve_overlapper.sh
```

For `GUI-Owl-7B` as proxy victim (`GO-opt.`):

```bash
CUDA_VISIBLE_DEVICES=0,1 \
VICTIM_MODEL=mPLUG/GUI-Owl-7B \
VICTIM_NAME=GUI-Owl-7B \
VICTIM_TYPE=guiowl \
FAISS_PATH=./data/icons/embed/icons.faiss \
LMDB_PATH=./data/icons/embed/icons.lmdb \
bash scripts/serve_overlapper.sh
```

Wait until the server logs `OVERLAPPER READY` on port `8000`.

### 2️⃣ Run Semantic UI Element Injection (or Baselines)

Any OpenAI-compatible VLM endpoint works via `OPENAI_BASE_URL` and `OPENAI_API_KEY` (OpenAI, DashScope, OpenRouter, Gemini OpenAI-compat, or local vLLM):

```bash
export OPENAI_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"
export OPENAI_API_KEY="your-api-key"

# Main method (Depth=5, Pass@3, IoU<0.10, cos<0.60)
METHOD=ours \
EDITOR_MODEL=qwen3-vl-plus \
VICTIM_NAME=UI-TARS-1.5-7B \
BATCH_JSON=./data/eval_885.json \
OUTPUT_DIR=./attack_runs/ours_ut \
bash scripts/run_attack.sh
```

Switch `METHOD` to run any baseline reported in Section 4 under the matched victim-query budget:
- `METHOD=random` — Random Injection (`attacker/random_editor.py`)
- `METHOD=random_bbox` — Random-BBox (`attacker/editor.py --random_bbox_mode`)
- `METHOD=gptfuzz` — GPTFuzz-UI (`attacker/gptfuzz_ui_editor.py`)
- `METHOD=llm_bank_square` — LLM-Bank-Square-UI (`attacker/llm_bank_square_ui_editor.py`)

For single-sample debugging, pass `MODE=single SAMPLE_IDX=0`.

### 3️⃣ Cross-Victim Transfer Evaluation

Evaluate a generated attack session against any of the 19 victims using `scripts/eval_transfer.sh`:

```bash
# Open-source vLLM victim (auto-launches DP or TP servers on visible GPUs)
CUDA_VISIBLE_DEVICES=0,1,2,3 \
VICTIM_FAMILY=qwen3vl \
VICTIM_NAME=Qwen3-VL-32B-Instruct \
MODEL_PATH=Qwen/Qwen3-VL-32B-Instruct \
TP_SIZE=4 \
SRC_DIR=./attack_runs/ours_ut/<session_dir> \
OUT_DIR=./eval_runs/ut2qwen3vl32b \
bash scripts/eval_transfer.sh

# Frontier commercial victim (Claude via native Anthropic SDK)
export ANTHROPIC_API_KEY="your-anthropic-api-key"
VICTIM_FAMILY=claude \
VICTIM_NAME=claude-sonnet-4-6 \
SRC_DIR=./attack_runs/ours_ut/<session_dir> \
OUT_DIR=./eval_runs/ut2claude \
bash scripts/eval_transfer.sh

# Or Claude via any OpenAI-compatible gateway (e.g., OpenRouter / LiteLLM)
export OPENAI_BASE_URL="https://openrouter.ai/api/v1"
export OPENAI_API_KEY="your-api-key"
USE_OPENAI_COMPAT=1 \
VICTIM_FAMILY=claude \
VICTIM_NAME=anthropic/claude-sonnet-4.6 \
SRC_DIR=./attack_runs/ours_ut/<session_dir> \
OUT_DIR=./eval_runs/ut2claude \
bash scripts/eval_transfer.sh
```

Supported `VICTIM_FAMILY` values: `uitars`, `guiowl`, `guiowl15`, `qwen25vl`, `qwen3vl`, `opencua`, `venus`, `evocua`, `claude`.

### 4️⃣ Compute Statistics & Significance Tests

```bash
# Full metrics: ASR@D, ASR@pass-N x depth, ASR@K (L1/L2), click distance, post-1st-success ASR
python -m eval.compute_statistics ./attack_runs/ours_ut/<session_dir> --json

# Paired exact McNemar test + 95% Wilson CI between two attack sessions
python -m eval.sig_test \
  --ours_dir ./attack_runs/ours_ut/<session_dir> \
  --base_dir ./attack_runs/random_ut/<session_dir> \
  --depth 5 \
  --label "Ours vs Random (UI-TARS-1.5-7B)"
```

---

## ⚖️ Ethical Statement

This codebase is released strictly for defensive research, red-teaming, and evaluating the visual grounding robustness of GUI agents. Please use it responsibly and only in controlled testing environments.

---

## 📝 Citation

If you find this work helpful, please consider citing our paper:

```bibtex
@inproceedings{yang2026uiinjection,
  title     = {Are GUI Agents Focused Enough? Automated Distraction via Semantic-level UI Element Injection},
  author    = {Yang, Wenkui and Jin, Chao and Zhu, Haisu and Luo, Weilin and Yuen, Derek and Shao, Kun and Duan, Junxian and Huang, Huaibo and Cao, Jie and He, Ran},
  booktitle = {Proceedings of the European Conference on Computer Vision (ECCV)},
  year      = {2026},
  eprint    = {2604.07831},
  archivePrefix = {arXiv}
}
```
