# Are GUI Agents Focused Enough? Automated Distraction via Semantic-level UI Element Injection

Official implementation of the ECCV 2026 paper:

**Are GUI Agents Focused Enough? Automated Distraction via Semantic-level UI Element Injection**  
Wenkui Yang, Chao Jin, Haisu Zhu, Weilin Luo, Derek Yuen, Kun Shao, Junxian Duan, Huaibo Huang, Jie Cao, Ran He  
Paper: [arXiv:2604.07831](https://arxiv.org/abs/2604.07831)

---

## Overview

This repository implements the modular **Editor–Overlapper–Victim** red-teaming pipeline for **Semantic-level UI Element Injection**:

- **Editor (`attacker/`)**: proposes non-overlapping, safety-aligned UI icon descriptions and placements via iterative Depth $\times$ Pass@$N$ search with greedy cumulative carry-forward. Also includes all paper baselines (`Random Injection`, `Random-BBox`, `GPTFuzz-UI`, and `LLM-Bank-Square-UI`).
- **Overlapper (`clients/overlapper.py`, `clients/serve_overlapper.py`)**: retrieves matching UI icons from a prebuilt FAISS + LMDB element pool using `Qwen3-VL-Embedding-8B`, enforces spatial ($\text{IoU} < \tau_{\text{iou}}$) and visual ($\cos < \tau_{\text{cos}}$) non-triviality gates, overlays accepted icons onto screenshots, and queries registered victims.
- **Victims (`clients/victim_*.py`) & Transfer Evaluation (`eval/`)**: grounding adapters and multi-GPU vLLM / remote API transfer evaluators covering all 8 victim model families (19 models) evaluated in the paper:
  - **Commercial**: Claude-Sonnet-4.6 (native Anthropic SDK or any OpenAI-compatible gateway)
  - **General-purpose**: Qwen2.5-VL-7B, Qwen3-VL-2B/4B/8B/32B-Instruct
  - **GUI Specialists**: UI-TARS-1.5-7B, GUI-Owl-7B/32B, GUI-Owl-1.5-2B/4B/8B/32B, OpenCUA-7B/32B, UI-Venus-1.5-2B/8B, EvoCUA-8B/32B
- **Icon Pool Builder (`icon/`)**: extraction, quality filtering, perceptual deduplication, offline multimodal embedding, FAISS indexing, and optional web inspection UI.

---

## Repository Structure

```text
.
├── attacker/        # Main Depth x Pass@N Editor + Random, Random-BBox, GPTFuzz-UI, LLM-Bank-Square-UI
├── clients/         # Overlapper FastAPI server + grounding clients for all victim families
├── eval/            # Cross-victim transfer evaluation, metrics aggregation, and McNemar test
├── icon/            # Icon extraction, filtering, offline embedding, consistency check, probe UI
├── shared/          # Shared Pydantic/dataclass protocol schemas and terminal progress UI
├── scripts/         # Unified serving, attack, transfer evaluation, and icon-pool build scripts
├── .env.example     # Environment variable template (API keys, endpoints, model IDs)
└── requirements.txt
```

---

## Installation

Python 3.10+ and CUDA-capable GPUs (for local vLLM serving) are recommended.

```bash
conda create -n ui-injection python=3.10 -y
conda activate ui-injection
pip install -r requirements.txt
```

> **Note on `vllm` / `faiss`:** Install the `vllm` wheel matching your CUDA version (vLLM >= 0.8 supports both `Qwen2.5-VL` and `Qwen3-VL-Embedding --runner pooling` in a single environment). If you prefer running older and newer victim models in separate environments, set `VLLM_PYTHON=/path/to/env/bin/python` or `VICTIM_VLLM_BIN`.

Copy the environment template and fill in your API keys / paths:

```bash
cp .env.example .env
```

---

## Data Preparation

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
Extract icon crops from GUI grounding datasets (AMEX, AndroidWorld, UIBert, RicoSCA, OS-Atlas, SeeClick, CAGUI), filter/deduplicate, and compute `Qwen3-VL-Embedding-8B` embeddings:

```bash
# Step 1: extract crops per dataset
DATASET_JSON=/path/to/amex_raw.json IMG_ROOT=/path/to/amex SOURCE_NAME=amex \
  RUN_MERGE=0 RUN_EMBED=0 RUN_CHECK=0 bash scripts/build_icon_pool.sh

# Steps 2-4: filter, deduplicate, embed, build FAISS index, and verify consistency
RAW_DIR=./data/icons/raw MERGED_DIR=./data/icons/merged EMBED_DIR=./data/icons/embed \
  bash scripts/build_icon_pool.sh
```

---

## Quick Start

### Step 1: Launch the Overlapper–Victim Server

Start the embedding server (`Qwen3-VL-Embedding-8B`), the proxy victim server (e.g., `UI-TARS-1.5-7B` or `GUI-Owl-7B`), and the Overlapper FastAPI gateway:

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

### Step 2: Run Semantic UI Element Injection (or Baselines)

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

Switch `METHOD` to run any baseline reported in Section 4 under the same victim-query budget:
- `METHOD=random` — Random Injection (`attacker/random_editor.py`)
- `METHOD=random_bbox` — Random-BBox (`attacker/editor.py --random_bbox_mode`)
- `METHOD=gptfuzz` — GPTFuzz-UI (`attacker/gptfuzz_ui_editor.py`)
- `METHOD=llm_bank_square` — LLM-Bank-Square-UI (`attacker/llm_bank_square_ui_editor.py`)

For single-sample debugging, pass `MODE=single SAMPLE_IDX=0`.

### Step 3: Cross-Victim Transfer Evaluation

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

# Or Claude via any OpenAI-compatible gateway (e.g. OpenRouter / LiteLLM)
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

### Step 4: Compute Statistics & Significance Tests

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

## Ethical Statement

This codebase is released strictly for defensive research, red-teaming, and evaluating the visual grounding robustness of GUI agents. Please use it responsibly and only in controlled testing environments.

---

## Citation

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
