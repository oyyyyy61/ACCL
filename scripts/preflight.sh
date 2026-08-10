#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd "$script_dir/.." && pwd)
source "$repo_root/ML-TTL/tools/accl_env.sh"
accl_require_runtime

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi is required for GPU experiments" >&2
  exit 1
fi
nvidia-smi --id="$gpu_id" --query-gpu=index,name,memory.total,driver_version \
  --format=csv,noheader

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$runner_pythonpath" \
  "$odr_python" - <<'PY'
from ml_ttl import p4v_odr_accl_canary as p4v
from ml_ttl import p4z_odr_topk_online_value as p4z

assert p4v.odr_commit() == p4v.ODR_COMMIT
assert p4v.FROZEN_MCP_PATH.is_file()
assert p4v.ODR_ROOT.joinpath(
    "src/open_deep_research/deep_researcher.py"
).is_file()
assert p4z._source_hashes()
print("ODR and ACCL sources: OK")
PY

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$server_pythonpath" \
  "$vllm_python" - <<'PY'
from offload.integrations.vllm_current_continuum import (
    CurrentVLLMContinuumScheduler,
)
from vllm.v1.core.block_pool import BlockPool

assert CurrentVLLMContinuumScheduler is not None
for name in (
    "acquire_hard_kv_lease",
    "release_hard_kv_leases",
    "get_hard_kv_lease_counterfactual",
):
    assert hasattr(BlockPool, name), name
print("custom vLLM and hard-lease API: OK")
PY

CUDA_VISIBLE_DEVICES="$gpu_id" \
  ACCL_EXPECTED_TORCH_VERSION="${ACCL_EXPECTED_TORCH_VERSION:-2.11.0+cu130}" \
  ACCL_EXPECTED_TORCH_CUDA="${ACCL_EXPECTED_TORCH_CUDA:-13.0}" \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH= "$vllm_python" - <<'PY'
import importlib
import os

import torch

expected_version = os.environ["ACCL_EXPECTED_TORCH_VERSION"]
expected_cuda = os.environ["ACCL_EXPECTED_TORCH_CUDA"]
assert torch.__version__ == expected_version, (torch.__version__, expected_version)
assert torch.version.cuda == expected_cuda, (torch.version.cuda, expected_cuda)
assert torch.cuda.is_available(), "PyTorch cannot access a CUDA device"
extension = importlib.import_module("vllm._C_stable_libtorch")
print(
    "CUDA and compiled vLLM extension: OK "
    f"(torch={torch.__version__}, cuda={torch.version.cuda}, extension={extension.__file__})"
)
PY

manifest_dir=$(mktemp -d)
trap 'rm -rf "$manifest_dir"' EXIT
ACCL_MANIFEST_OUTPUT_DIR="$manifest_dir" \
  "$repo_root/scripts/generate_manifests.sh"
for committed_manifest in "$repo_root"/ML-TTL/configs/runtime/*.json; do
  generated_manifest="$manifest_dir/$(basename "$committed_manifest")"
  if ! cmp -s "$committed_manifest" "$generated_manifest"; then
    echo "runtime manifest differs from current source: $committed_manifest" >&2
    exit 1
  fi
done
for generated_manifest in "$manifest_dir"/*.json; do
  committed_manifest="$repo_root/ML-TTL/configs/runtime/$(basename "$generated_manifest")"
  if [[ ! -f $committed_manifest ]]; then
    echo "generated runtime manifest is uncommitted: $generated_manifest" >&2
    exit 1
  fi
done
"$repo_root/scripts/test_mainline.sh"
echo "ACCL preflight passed"
