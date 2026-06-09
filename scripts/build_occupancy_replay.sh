#!/usr/bin/env bash
# Build the occupancy REPLAY artifacts (the pre-extracted predictions the torch-free server serves) in
# ONE command. Wraps scripts/gen_example_occupancy_artifacts.py so a teammate does not have to remember
# its flag soup. The model export itself (running the checkpoint) is NOT done here — it needs a GPU + the
# model code + the raw data, none of which live in this repo. You point this script at export CSVs you
# already produced (or at the committed example, which needs no build at all).
#
# This script is generic and carries no model/data/platform specifics: every path is an argument.
#
# ─────────────────────────────────────────────────────────────────────────────────────────────────────
# USAGE
#   scripts/build_occupancy_replay.sh \
#     --preds   <DIR of per-mode export CSVs: predictions_door_reset_*.csv / _rolling_*.csv / _uniform_*.csv> \
#     --data    <DIR of the raw merged CSVs: *_merged.csv / *_occupancy.csv / *_door_event.csv> \
#     --ingest  <PATH to the LOCAL gitignored ingest module (anonymizes platform schema)> \
#     --out     <ARTIFACTS_DIR>           # writes <ARTIFACTS_DIR>/house_0000
#     [--combos powerset|leave-one-out]   # default: powerset (all 127 capability subsets)
#     [--quantize uint8|float16|float32]  # default: from OCC_QUANTIZE, else float32 (lossless)
#     [--combo-preds <DIR>]               # OPTIONAL: per-combo export CSVs -> REAL per-combo replay
#
# WHAT EACH MODE PRODUCES (see docs/occupancy.md "Sensor combinations"):
#   default (no --combo-preds): the FULL combo is a real prediction; the 126 subset combos are an
#     ILLUSTRATIVE variation of it (NOT per-combo model outputs). Fine for UI/perf demos.
#   with --combo-preds: every one of the 127 combos replays a REAL masked prediction (matches live).
#     Build the per-combo export by running the masked inference once per combo (the live wrapper's
#     masked path, exported to CSV) into <DIR>; this script then threads them in. NOTE: a per-combo
#     exporter is a model-side tool you run on the GPU host; it is not part of this repo.
#
# After building, point the replay config at it (NO ckpt_path -> replay):
#   configs/occupancy-replay.yaml :  artifacts_dir: "<ARTIFACTS_DIR>/house_0000"
# or via env:  TSFM_OCC_ARTIFACTS_DIR=<ARTIFACTS_DIR>/house_0000
#
# Validate before committing (docs/occupancy.md "Integrating a real checkpoint"): meta.steps == export
# rows; honest door_reset AUROC ~0.97 (rolling < door_reset, uniform ~0.5); sensors reproduce from source.
#
# ZERO-ARG MODE: this script first sources the gitignored space_live/occupancy_env.sh and DEFAULTS every
# flag from it, so once that env file is filled (copy space_live/occupancy_env.example.sh) you can run:
#       bash scripts/build_occupancy_replay.sh        # no flags needed
#   --preds      <- OCC_FULL_PREDS_DIR     (full-combo export = the timeline)
#   --combo-preds<- OCC_COMBO_PREDS_DIR    (STEP 2 out; used ONLY if that dir exists -> real per-combo)
#   --data       <- OCC_DATA_DIR
#   --ingest     <- OCC_INGEST             (default space_live/occupancy_real_ingest.py)
#   --out        <- OCC_ARTIFACTS_OUT      (default src/tsfm_playground/occupancy_demo_artifacts)
#   --combos     <- OCC_COMBOS             (default powerset)
#   --quantize   <- OCC_QUANTIZE           (default float32 — high-quality real-combo build)
# Any explicit flag on the command line still overrides its env default.
set -euo pipefail

# Repo root = parent of this script's dir, so the script (and the env source below) works from any cwd.
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"   # so repo-relative defaults (INGEST/OUT) + the env source resolve from the repo root

# host-specific / internal env (gitignored; never committed). Holds the OCC_* defaults below.
[ -f "$ROOT/space_live/occupancy_env.sh" ] && . "$ROOT/space_live/occupancy_env.sh"

# Defaults come from the env file (if it set them); the flag parser below overrides any of these.
PREDS="${OCC_FULL_PREDS_DIR:-}"
DATA="${OCC_DATA_DIR:-}"
INGEST="${OCC_INGEST:-space_live/occupancy_real_ingest.py}"
OUT="${OCC_ARTIFACTS_OUT:-src/tsfm_playground/occupancy_demo_artifacts}"
# Real per-combo replay is opt-in on the per-combo export dir EXISTING: default --combo-preds to
# OCC_COMBO_PREDS_DIR only when that dir is present (else the lightweight full-real + illustrative build).
COMBO_PREDS=""
if [ -n "${OCC_COMBO_PREDS_DIR:-}" ] && [ -d "${OCC_COMBO_PREDS_DIR}" ]; then
  COMBO_PREDS="$OCC_COMBO_PREDS_DIR"
fi
# Quantization default = float32 (OCC_QUANTIZE, the model's exact native precision, lossless) for the
# high-quality real-combo build. Pass --quantize float16 (clean, ~2 bytes) or uint8 (256 levels,
# smallest) to trade size for precision. The replay reader is dtype-aware, so any choice round-trips.
COMBOS="${OCC_COMBOS:-powerset}"; QUANTIZE="${OCC_QUANTIZE:-float32}"
# OPTIONAL window: carve a sub-period (e.g. the TEST window) out of a full-period export WITHOUT
# re-running the GPU export. OCC_WINDOW_START / OCC_WINDOW_END (or --window-start/--window-end) accept a
# UTC whole-day 'YYYY-MM-DD' OR an exact time 'YYYY-MM-DD HH:MM:SS' (end-inclusive). To reproduce the
# committed test window exactly: OCC_WINDOW_START="2026-04-20 15:14:50" OCC_WINDOW_END="2026-04-26 21:21:41".
# Unset => keep the whole exported period.
WINDOW_START="${OCC_WINDOW_START:-}"; WINDOW_END="${OCC_WINDOW_END:-}"

die() { echo "error: $*" >&2; exit 2; }

# The generator reads the full-combo curve as a BARE predictions_<mode>.csv from --from-real-preds, but a
# model export writes either predictions_<mode>__all.csv (the per-combo export's full combo) or a suffixed
# predictions_<mode>_<...>.csv (a single full export). Auto-create the bare-name symlink so no manual `ln`
# step is needed. Idempotent; never overwrites a real predictions_<mode>.csv.
normalize_preds_dir() {
  local dir="$1" m src
  for m in door_reset rolling uniform; do
    [ -e "$dir/predictions_${m}.csv" ] && continue                       # already bare
    if [ -e "$dir/predictions_${m}__all.csv" ]; then
      src="predictions_${m}__all.csv"                                    # per-combo export's full combo
    else                                                                 # a suffixed single full export
      src="$(cd "$dir" 2>/dev/null && ls "predictions_${m}_"*.csv 2>/dev/null \
             | grep -v "predictions_${m}__" | head -1 || true)"
    fi
    if [ -n "${src:-}" ] && [ -e "$dir/$src" ]; then
      ln -sf "$src" "$dir/predictions_${m}.csv" && echo ">> linked predictions_${m}.csv -> $src"
    fi
  done
}

while [ $# -gt 0 ]; do
  case "$1" in
    --preds)       PREDS="${2:?}"; shift 2 ;;
    --data)        DATA="${2:?}"; shift 2 ;;
    --ingest)      INGEST="${2:?}"; shift 2 ;;
    --out)         OUT="${2:?}"; shift 2 ;;
    --combo-preds) COMBO_PREDS="${2:?}"; shift 2 ;;
    --combos)      COMBOS="${2:?}"; shift 2 ;;
    --quantize)    QUANTIZE="${2:?}"; shift 2 ;;
    --window-start) WINDOW_START="${2:?}"; shift 2 ;;
    --window-end)   WINDOW_END="${2:?}"; shift 2 ;;
    -h|--help)     sed -n '2,46p' "$0"; exit 0 ;;
    *)             die "unknown arg: $1 (try --help)" ;;
  esac
done

[ -n "$PREDS" ]  || die "--preds is unset and OCC_FULL_PREDS_DIR is empty — pass --preds or set it in space_live/occupancy_env.sh"
[ -n "$DATA" ]   || die "--data is unset and OCC_DATA_DIR is empty — pass --data or set it in space_live/occupancy_env.sh"
[ -n "$INGEST" ] || die "--ingest is unset and OCC_INGEST is empty — pass --ingest or set it in space_live/occupancy_env.sh"
[ -n "$OUT" ]    || die "--out is unset and OCC_ARTIFACTS_OUT is empty — pass --out or set it in space_live/occupancy_env.sh"
[ -d "$PREDS" ]  || die "--preds dir does not exist: $PREDS"
[ -d "$DATA" ]   || die "--data dir does not exist: $DATA"
[ -f "$INGEST" ] || die "--ingest module does not exist: $INGEST"

# Auto-create the bare predictions_<mode>.csv links the generator expects (no manual `ln` step).
normalize_preds_dir "$PREDS"

# ROOT was resolved at the top (before sourcing the env file).
GEN="$ROOT/scripts/gen_example_occupancy_artifacts.py"
[ -f "$GEN" ] || die "generator not found: $GEN"

# The generator writes the artifacts directly into its --out (which must be the house_0000 dir). Accept
# --out either as the PARENT (we append house_0000) or as the house_0000 dir itself (no double append).
case "$OUT" in
  */house_0000|*/house_0000/) HOUSE_OUT="${OUT%/}" ;;
  *)                          HOUSE_OUT="${OUT%/}/house_0000" ;;
esac

ARGS=( "$GEN"
  --from-real-preds "$PREDS"
  --from-real       "$DATA"
  --real-module     "$INGEST"
  --combos          "$COMBOS"
  --quantize        "$QUANTIZE"
  --out             "$HOUSE_OUT" )
[ -n "$WINDOW_START" ] && ARGS+=( --window-start "$WINDOW_START" )
[ -n "$WINDOW_END" ]   && ARGS+=( --window-end "$WINDOW_END" )
{ [ -n "$WINDOW_START" ] || [ -n "$WINDOW_END" ]; } && \
  echo ">> windowing the export to [${WINDOW_START:-export-start} .. ${WINDOW_END:-export-end}]"

if [ -n "$COMBO_PREDS" ]; then
  [ -d "$COMBO_PREDS" ] || die "--combo-preds dir does not exist: $COMBO_PREDS"
  # Real-per-combo build. The generator consumes per-combo export CSVs through the same --from-real-preds
  # seam; the local ingest module is responsible for discovering the per-combo files. (If your generator
  # build predates per-combo support, extend gen_example_occupancy_artifacts._write_real_artifacts to read
  # one export per combo instead of synthesizing subset deltas — see docs/occupancy.md.)
  ARGS+=( --from-real-combo-preds "$COMBO_PREDS" )
  echo ">> building REAL per-combo replay artifacts (127 combos) from $COMBO_PREDS"
else
  echo ">> building replay artifacts: full combo REAL + illustrative subsets (default)"
fi

# Pick a python: an explicit $PYTHON wins; else `uv run python` if uv is on PATH (the dev venv); else
# plain `python` (the GPU/SPACE env where the playground is pip-installed). gen is torch-free, so any
# env that has the playground + pandas runs it.
if [ -n "${PYTHON:-}" ]; then PY=( $PYTHON )
elif command -v uv >/dev/null 2>&1; then PY=( uv run python )
else PY=( python ); fi

# The generator needs the playground importable (tsfm_playground.occupancy_artifacts). Auto-install it
# into the chosen env if missing, so a fresh host runs zero-arg (the generator itself is torch-free).
if ! "${PY[@]}" -c "import tsfm_playground" >/dev/null 2>&1; then
  echo ">> tsfm_playground not importable — installing (pip install -e .) ..." >&2
  "${PY[@]}" -m pip install -e . -q
fi

echo ">> ${PY[*]} ${ARGS[*]}"
"${PY[@]}" "${ARGS[@]}"

echo ""
echo "DONE -> $HOUSE_OUT"
echo "Serve + verify (torch-free; NO uv / model needed):"
echo "    bash scripts/run_occupancy.sh replay &     # NOT 'uv run tsfm-playground' (uv may be off PATH)"
echo "    bash scripts/check_occupancy_live.sh        # expect raw.mode == replay (kill any live server first)"
