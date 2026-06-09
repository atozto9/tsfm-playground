#!/usr/bin/env bash
# Stable, ONE-command launcher for the occupancy demo server — so you never re-assemble flags by hand.
#
#   bash scripts/run_occupancy.sh live      # real-time GPU inference   (needs a torch env + checkpoint)
#   bash scripts/run_occupancy.sh replay    # pre-extracted predictions (torch-free; no GPU)
#   bash scripts/run_occupancy.sh configs/whatever.yaml [extra args]   # any explicit config
#
# Why this exists / what it hardens:
#   * Runs `python -m tsfm_playground` instead of the `tsfm-playground` console script, so it works even
#     when that script's bin dir is not on PATH (the "tsfm-playground: command not found" you hit on a
#     fresh host). Auto-installs the package into the CURRENT env (pip install -e .) if it is missing.
#   * Sets the env each mode needs (live: HF_HUB_OFFLINE + PYTHONPATH=$PWD/space_live for the bindings).
#   * Sources a gitignored space_live/occupancy_env.sh first, so host-specific / internal values (e.g.
#     `export HF_HOME=/abs/path/to/hf_cache` for offline Chronos-2) live OUTSIDE the committed repo.
#     Create it ONCE:   echo 'export HF_HOME=/abs/path/to/hf_cache' > space_live/occupancy_env.sh
#
# Override the interpreter with PYTHON=... (e.g. PYTHON="conda run -n myenv python").
set -euo pipefail
cd "$(dirname "$0")/.."

# 1) host-specific / internal env (gitignored; never committed).
[ -f space_live/occupancy_env.sh ] && . space_live/occupancy_env.sh

# 2) resolve the mode -> config.
MODE="${1:-}"; shift 2>/dev/null || true
case "$MODE" in
  live)    CONFIG="configs/occupancy-space.yaml" ;;
  replay)  CONFIG="configs/occupancy-replay.yaml" ;;
  "")      echo "usage: $0 {live|replay|<config.yaml>} [extra tsfm-playground args]" >&2; exit 2 ;;
  *)       CONFIG="$MODE" ;;   # treat the first arg as an explicit config path
esac
[ -f "$CONFIG" ] || { echo "error: config not found: $CONFIG" >&2; exit 2; }

# 3) pick the interpreter. $PYTHON wins. replay is torch-free -> uv is fine; live needs a real torch env.
if [ -n "${PYTHON:-}" ]; then PY=( $PYTHON )
elif [ "$MODE" = replay ] && command -v uv >/dev/null 2>&1; then PY=( uv run python )
else PY=( python ); fi

# 4) live needs Chronos-2 offline + the live bindings on PYTHONPATH.
if [ "$MODE" = live ] || [ "$CONFIG" = "configs/occupancy-space.yaml" ]; then
  export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
  export PYTHONPATH="$PWD/space_live:${PYTHONPATH:-}"
  [ -n "${HF_HOME:-}" ] || echo ">> note: HF_HOME is not set — offline Chronos-2 needs it (put it in space_live/occupancy_env.sh)." >&2
fi

# 5) make sure the package is importable in THIS env (the console script may be absent on a fresh host).
if ! "${PY[@]}" -c "import tsfm_playground" >/dev/null 2>&1; then
  echo ">> tsfm_playground not importable in this env — installing (pip install -e .) ..." >&2
  "${PY[@]}" -m pip install -e . -q
fi

echo ">> ${PY[*]} -m tsfm_playground --config $CONFIG $*" >&2
exec "${PY[@]}" -m tsfm_playground --config "$CONFIG" "$@"
