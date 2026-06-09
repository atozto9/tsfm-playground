# shellcheck shell=bash
# ───────────────────────────────────────────────────────────────────────────────────────────────────
# occupancy_env.example.sh — TEMPLATE for the ONE host-specific env file the occupancy scripts source.
#
#   cp space_live/occupancy_env.example.sh space_live/occupancy_env.sh   # then fill in the <...> values
#
# space_live/occupancy_env.sh is GITIGNORED — it holds your host's real paths / model flags and is NEVER
# committed. Fill it in once; then every stage runs with zero (or minimal) args:
#
#   bash scripts/export_occupancy_combos.sh      # STEP 2 (GPU): run the model -> per-combo CSVs
#   bash scripts/build_occupancy_replay.sh       # STEP 3 (CPU): CSVs -> torch-free replay artifacts
#   bash scripts/run_occupancy.sh replay         # serve the artifacts (replay; no GPU)
#   bash scripts/run_occupancy.sh live           # serve the checkpoint per request (live; GPU)
#
# Every value below is sourced by those scripts. Leave a var unset to take the script's built-in default.
# ───────────────────────────────────────────────────────────────────────────────────────────────────

# ── LIVE serving (scripts/run_occupancy.sh live) ────────────────────────────────────────────────────
# Offline HuggingFace cache dir for the Chronos-2 embedding model (HF_HUB_OFFLINE=1 is set for you).
export HF_HOME="<abs-path-to-your-hf-cache-dir>"

# ── STEP 2: model export (scripts/export_occupancy_combos.sh) ───────────────────────────────────────
# The dataset/source/checkpoint flags for space_live/export_occupancy_combos.py, as ONE string. The
# committed wrapper just expands this, so the host-specific paths live ONLY here. Keep it on one logical
# line (it is word-split into argv). Run the tool's  --help  for the exact set your data adapter needs:
#       python space_live/export_occupancy_combos.py --help
# Generic STRUCTURE (replace each <...>; the dataset-specific CSV/cache flags vary by --source):
#   --ctx-ablation-dir <abs-path-to-the-inference-stack-dir>
#   --source           <dataset>
#   <dataset-specific input flags: the raw CSV paths / a cache dir for that --source>
#   --checkpoint       <abs-path-to-the-occupancy-checkpoint.pt>
#   --base-yaml        <abs-path-to-the-base-config.yaml>     # data windows + sensor type-id map
export OCC_EXPORT_MODEL_FLAGS="\
  --ctx-ablation-dir <abs-path-to-the-inference-stack-dir> \
  --source <dataset> \
  <dataset-specific input flags; see --help> \
  --checkpoint <abs-path-to-the-occupancy-checkpoint.pt> \
  --base-yaml <abs-path-to-the-base-config.yaml>"

# Decode modes to export (optional; default below). Space-separated, word-split into argv.
export OCC_MODES="door_reset rolling uniform"
# Combo set to export (optional; default powerset = all 127 capability subsets).
export OCC_COMBOS="powerset"
# Where STEP 2 writes its per-combo CSVs. STEP 3 reads this back as --combo-preds (real per-combo replay).
export OCC_COMBO_PREDS_DIR="<abs-path-to-step2-out-dir>"

# ── STEP 3: replay-artifact build (scripts/build_occupancy_replay.sh) ───────────────────────────────
# The full-combo export dir (a single export covering the whole window) — this provides the shared
# timeline + sensors that STEP 3 reindexes every per-combo curve onto. (May be the same dir as
# OCC_COMBO_PREDS_DIR if your full-combo CSV lives alongside the per-combo ones.)
export OCC_FULL_PREDS_DIR="<abs-path-to-full-combo-export-dir>"
# The raw merged CSV dir (the real source data the artifacts reproduce sensors from). LOCAL-only.
export OCC_DATA_DIR="<abs-path-to-raw-merged-csv-dir>"
# Local ingest module that maps the source schema into the generic artifact shape (gitignored).
export OCC_INGEST="space_live/occupancy_real_ingest.py"
# Where the built artifacts land (a house_0000/ dir is written under this). The repo default below is the
# committed example-artifacts location; point it elsewhere (e.g. a shared mount) for large/private builds.
export OCC_ARTIFACTS_OUT="src/tsfm_playground/occupancy_demo_artifacts"
# Delta dtype for the build. float32 = the model's exact precision (recommended for the real-combo build);
# float16 = clean + small (good for committing); uint8 = smallest.
export OCC_QUANTIZE="float32"
