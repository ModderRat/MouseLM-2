#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HOST="${MOUSELM_HOST:?Set MOUSELM_HOST=user@GPU_IP first}"
REMOTE_DIR="${MOUSELM_REMOTE_DIR:-MouseLM-2-v2}"
ACTION="${1:-}"
shift || true
case "$ACTION" in
  push)
    ssh "$HOST" "mkdir -p '$REMOTE_DIR'"
    rsync -av --progress --exclude='.venv/' --exclude='resources/' --exclude='datasets/' --exclude='data/' --exclude='checkpoints/' --exclude='logs/' --exclude='__pycache__/' "$ROOT/" "$HOST:$REMOTE_DIR/"
    ;;
  setup)
    ssh "$HOST" "cd '$REMOTE_DIR' && bash scripts/cloud_remote_setup.sh"
    ;;
  run)
    ssh "$HOST" "cd '$REMOTE_DIR' && HF_HOME=/tmp/mouselm_hf_cache HF_DATASETS_CACHE=/tmp/mouselm_hf_cache/datasets .venv/bin/python scripts/train_pretrain_1b.py $*"
    ;;
  pull)
    mkdir -p "$ROOT/checkpoints/1b_pretrain" "$ROOT/logs"
    rsync -av --progress "$HOST:$REMOTE_DIR/checkpoints/1b_pretrain/" "$ROOT/checkpoints/1b_pretrain/"
    rsync -av --progress "$HOST:$REMOTE_DIR/logs/" "$ROOT/logs/"
    ;;
  status)
    ssh "$HOST" "cd '$REMOTE_DIR' && nvidia-smi && du -sh checkpoints/1b_pretrain 2>/dev/null || true"
    ;;
  *)
    echo "Usage: MOUSELM_HOST=user@GPU_IP $0 {push|setup|run|pull|status} [training args]"
    exit 2
    ;;
esac
