#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/pip install -r requirements-cloud.txt

.venv/bin/python - <<'PY'
import torch
import bitsandbytes as bnb

print("PyTorch:", torch.__version__)
print("bitsandbytes:", bnb.__version__)

if not torch.cuda.is_available():
    raise SystemExit("ERROR: CUDA GPU unavailable.")

print("GPU:", torch.cuda.get_device_name(0))
bf16 = torch.cuda.is_bf16_supported()
print("Training precision:", "BF16" if bf16 else "FP16")

parameter = torch.nn.Parameter(torch.ones(4096, device="cuda"))
optimizer = bnb.optim.AdamW8bit([parameter], lr=1e-3)
parameter.grad = torch.ones_like(parameter)
optimizer.step()
torch.cuda.synchronize()

print("8-bit AdamW GPU test: PASSED")
print("Cloud setup validation: PASSED")
PY
