#!/usr/bin/env bash
# STEP 2 — model export (GPU). Run the checkpoint masked per (decode_mode, capability combo) and write
# one CSV per combo. This is the EXPENSIVE, GPU-bound stage; STEP 3 (scripts/build_occupancy_replay.sh)
# then consumes these CSVs into the torch-free replay artifacts.
#
# This wrapper exists so you fill in the host-specific / model-specific values ONCE (in the gitignored
# space_live/occupancy_env.sh) and then run STEP 2 with zero args:
#
#   bash scripts/export_occupancy_combos.sh
#
# Extra args pass straight through to the python tool, e.g. resume / overwrite / a smaller window:
#
#   bash scripts/export_occupancy_combos.sh --overwrite
#   bash scripts/export_occupancy_combos.sh --modes door_reset            # one mode only
#
# What it needs from the env file (copy space_live/occupancy_env.example.sh -> space_live/occupancy_env.sh
# and fill it in):
#   * OCC_EXPORT_MODEL_FLAGS  — the dataset/source/checkpoint flag string for the python tool (the
#     host-specific paths; this committed wrapper NEVER names them — see the example template + the tool's
#     own  --help  for the exact set your data adapter requires).
#   * OCC_COMBO_PREDS_DIR     — where the per-combo CSVs are written (STEP 3 reads this as --combo-preds).
#   * OCC_MODES   (optional)  — decode modes; default "door_reset rolling uniform".
#   * OCC_COMBOS  (optional)  — combo set; default "powerset" (all 127 capability subsets).
#
# RESUMABLE: the tool skips any (mode, combo) whose CSV already exists unless you pass --overwrite, so a
# re-run after an interruption continues where it stopped. 127 combos x 3 modes = 381 masked forwards;
# budget tens of seconds per forward on the GPU.
#
# Override the interpreter with PYTHON=... (e.g. PYTHON="conda run -n myenv python"). STEP 2 needs torch,
# so the default is plain `python` in your model env — NOT `uv` (the dev venv is torch-free).
set -euo pipefail
cd "$(dirname "$0")/.."

# 1) host-specific / internal env (gitignored; never committed). Holds OCC_EXPORT_MODEL_FLAGS et al.
[ -f space_live/occupancy_env.sh ] && . space_live/occupancy_env.sh

die() { echo "error: $*" >&2; exit 2; }

# 2) require the two things the committed wrapper cannot hardcode (they are host/model-specific).
[ -n "${OCC_EXPORT_MODEL_FLAGS:-}" ] || die "OCC_EXPORT_MODEL_FLAGS is unset — set it in space_live/occupancy_env.sh
       (copy space_live/occupancy_env.example.sh; it holds the dataset/source/checkpoint flags for
        space_live/export_occupancy_combos.py — run that tool's --help for the exact set)."
[ -n "${OCC_COMBO_PREDS_DIR:-}" ] || die "OCC_COMBO_PREDS_DIR is unset — set it in space_live/occupancy_env.sh
       (the dir STEP 2 writes per-combo CSVs into; STEP 3 reads it as --combo-preds)."

# 3) pick the interpreter. $PYTHON wins; else plain python (STEP 2 needs torch — do NOT use uv here).
if [ -n "${PYTHON:-}" ]; then PY=( $PYTHON ); else PY=( python ); fi

# 4) CUDA sanity check — STEP 2 is the model forward; on CPU it is impractical for 127x3 combos. Warn
#    (do not block: the python tool itself falls back to CPU, which is fine for a tiny smoke run).
if ! "${PY[@]}" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" >/dev/null 2>&1; then
  echo ">> WARNING: torch.cuda.is_available() is False (no GPU, or torch missing in this env)." >&2
  echo ">>          STEP 2 runs the model forward — on CPU it is impractical for 127x3 combos." >&2
  echo ">>          Run this on the GPU host in your torch env, or set PYTHON=... to one." >&2
fi

# 5) run. OCC_EXPORT_MODEL_FLAGS expands to the host-specific flags (intentionally word-split). This
#    committed wrapper never contains those flags; they live only in the gitignored env file.
echo ">> ${PY[*]} space_live/export_occupancy_combos.py \$OCC_EXPORT_MODEL_FLAGS --modes ${OCC_MODES:-door_reset rolling uniform} --combos ${OCC_COMBOS:-powerset} --out $OCC_COMBO_PREDS_DIR $*" >&2
# shellcheck disable=SC2086  # OCC_EXPORT_MODEL_FLAGS / OCC_MODES / OCC_COMBOS are deliberately word-split.
exec "${PY[@]}" space_live/export_occupancy_combos.py \
  $OCC_EXPORT_MODEL_FLAGS \
  --modes ${OCC_MODES:-door_reset rolling uniform} \
  --combos ${OCC_COMBOS:-powerset} \
  --out "$OCC_COMBO_PREDS_DIR" \
  "$@"
