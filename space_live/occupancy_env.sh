# shellcheck shell=bash
# Host/team env for the occupancy pipeline — sourced by ALL scripts/*occupancy*/run scripts so they run
# with NO manual setup after `git pull`. Values point at the team's shared /group-volume mount. A teammate
# on a different layout edits this file (it is committed for pull-and-run convenience, per owner decision;
# the same real paths already ship in configs/occupancy-space.yaml).
export HF_HOME=/group-volume/workspace/sunghwan.mun/hf_cache
export OCC=/group-volume/model/tsfm-playground/occupancy

# ── STEP 2: per-combo masked export (scripts/export_occupancy_combos.sh) ─────────────────────────────
export OCC_EXPORT_MODEL_FLAGS="\
  --ctx-ablation-dir /group-volume/workspace/sunghwan.mun/mygit3/tsm-trainer/examples/classification/apc_occupancy/ctx_ablation \
  --source apc \
  --apc-sensor-csv    $OCC/data/house_0000_merged/data/house_0000_merged.csv \
  --apc-occupancy-csv $OCC/data/house_0000_merged/data/house_0000_occupancy.csv \
  --apc-event-csv     $OCC/data/house_0000_merged/data/house_0000_door_event.csv \
  --apc-cache-dir     $OCC/models/embedding_cache/test \
  --checkpoint        $OCC/models/model_best.pt \
  --base-yaml         $OCC/models/_base_train-apc_test-apc.yaml"
export OCC_MODES="door_reset rolling uniform"
export OCC_COMBOS="powerset"
export OCC_COMBO_PREDS_DIR=$OCC/export_predictions_combos/20260608

# ── STEP 3: replay-artifact build (scripts/build_occupancy_replay.sh) ───────────────────────────────
# The per-combo dir's own '__all' CSV IS the full-combo curve -> use it for the timeline too (the build
# auto-creates the bare predictions_<mode>.csv link). So one dir feeds both --from-real-preds + --combo-preds.
export OCC_FULL_PREDS_DIR=$OCC/export_predictions_combos/20260608
export OCC_DATA_DIR=$OCC/data/house_0000_merged/data
export OCC_INGEST=space_live/occupancy_real_ingest.py
export OCC_ARTIFACTS_OUT=src/tsfm_playground/occupancy_demo_artifacts
export OCC_QUANTIZE=float32

# RUN (replay): the built artifacts the torch-free server SERVES. run_occupancy.sh sources this file, so
# `bash scripts/run_occupancy.sh replay` auto-serves these (TSFM_OCC_ARTIFACTS_DIR overrides the config;
# unset -> the packaged anonymized example). Same content as the build OUT, but kept OUTSIDE the git tree so
# `git pull`/`checkout` never conflict with locally-built real predictions.
export TSFM_OCC_ARTIFACTS_DIR=$OCC/occupancy_demo_artifacts/house_0000
