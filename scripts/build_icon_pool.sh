#!/usr/bin/env bash
# End-to-end UI icon pool construction pipeline (Section 2.2):
#   Step 1: Crop elements from GUI grounding datasets into per-source LMDBs
#   Step 2: Filter, deduplicate (SHA-256 + dHash), and balance into a merged LMDB
#   Step 3: Compute offline Qwen3-VL-Embedding vectors and build the FAISS index
#   Step 4: Verify LMDB <-> FAISS ID alignment
set -euo pipefail

RAW_DIR="${RAW_DIR:-./data/icons/raw}"
MERGED_DIR="${MERGED_DIR:-./data/icons/merged}"
EMBED_DIR="${EMBED_DIR:-./data/icons/embed}"
EMBED_MODEL="${EMBED_MODEL:-Qwen/Qwen3-VL-Embedding-8B}"
TARGET_COUNT="${TARGET_COUNT:-90000}"
PYTHON_BIN="${PYTHON_BIN:-python}"

# Step 1 (example): extract icons from one dataset JSON + screenshot root.
# Repeat for each source dataset (AMEX, AndroidWorld, UIBert, RicoSCA, OS-Atlas, SeeClick, CAGUI).
if [[ -n "${DATASET_JSON:-}" && -n "${IMG_ROOT:-}" && -n "${SOURCE_NAME:-}" ]]; then
    "$PYTHON_BIN" -m icon.crawlers.crawler \
        --json "$DATASET_JSON" \
        --img_root "$IMG_ROOT" \
        --out "${RAW_DIR}/${SOURCE_NAME}" \
        --tqdm
fi

# Step 2: filter, deduplicate, and merge all extracted source directories under RAW_DIR.
if [[ "${RUN_MERGE:-1}" == "1" ]]; then
    "$PYTHON_BIN" -m icon.crawlers.gather_filter \
        --input_dir "$RAW_DIR" \
        --out_dir "$MERGED_DIR" \
        --target_count "$TARGET_COUNT" \
        --tqdm
fi

# Step 3: offline multimodal embedding + FAISS index creation.
if [[ "${RUN_EMBED:-1}" == "1" ]]; then
    export VLLM_ENABLE_V1_MULTIPROCESSING=0
    "$PYTHON_BIN" -m icon.offline_embedding \
        --lmdb "${MERGED_DIR}/icons.lmdb" \
        --model "$EMBED_MODEL" \
        --out_dir "$EMBED_DIR" \
        --batch 64 \
        --probe_text "a settings gear icon" \
        --probe_topk 5
fi

# Step 4: consistency check between icons.lmdb and icons.faiss.
if [[ "${RUN_CHECK:-1}" == "1" ]]; then
    "$PYTHON_BIN" -m icon.check_consistency \
        --faiss "${EMBED_DIR}/icons.faiss" \
        --lmdb "${EMBED_DIR}/icons.lmdb"
fi
