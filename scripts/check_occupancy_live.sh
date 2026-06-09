#!/usr/bin/env bash
# Health check for the occupancy inference path. Run AFTER the server is up:
#   tsfm-playground --config configs/occupancy-space.yaml    # live (Mode A, GPU); see the config header
#   bash scripts/check_occupancy_live.sh                     # defaults to http://localhost:7860
#
# PASS means: inference returns predictions on the REAL date grid AND the sensor panel binds. It accepts
# BOTH raw.mode == "live" (GPU) and "replay" (pre-extracted artifacts) and prints which one ran, so the
# same check verifies configs/occupancy-space.yaml (live) and configs/occupancy-replay.yaml (replay).
# Exits non-zero on the first failed check so it is CI/script friendly.
set -uo pipefail
BASE="${1:-http://localhost:7860}"
fail() { echo "  ✗ FAIL: $1"; exit 1; }

echo "[1/3] GET /sensors  (expect 200 + anonymized <cap>_<n> devices) ..."
curl -fsS "$BASE/api/usecases/occupancy_classification/sensors" -o /tmp/occ_sensors.json \
  || fail "/sensors did not return 200 (sensors_fn not bound? PYTHONPATH=\$PWD/space_live missing?)"
python3 - <<'PY' || exit 1
import json
d = json.load(open("/tmp/occ_sensors.json"))
devs = d.get("devices") or d.get("capabilities") or []
print(f"  ✓ devices ({len(devs)}): {devs[:6]}{' ...' if len(devs) > 6 else ''}")
assert devs, "no devices in /sensors response"
assert all("_" in str(x) for x in devs), f"device labels look un-anonymized: {devs[:3]}"
PY

echo "[2/3] POST /infer door_reset  (expect mode live|replay + REAL 2026-04 dates) ..."
code=$(curl -sS -o /tmp/occ_infer.json -w '%{http_code}' -X POST \
  "$BASE/api/usecases/occupancy_classification/infer" \
  -H 'content-type: application/json' -d '{"decode_mode":"door_reset"}')
if [ "$code" != "200" ]; then
  echo "  HTTP $code — the inference raised. Server error detail:"
  python3 -c "import json,sys; print('   ', json.load(open('/tmp/occ_infer.json')).get('detail', open('/tmp/occ_infer.json').read()))" 2>/dev/null \
    || sed 's/^/    /' /tmp/occ_infer.json
  fail "/infer returned $code (see the detail above — that is the exception run_occupancy_usecase raised)"
fi
python3 - <<'PY' || exit 1
import json
# /infer returns a UsecaseResponse: the occupancy fields are NESTED under raw (raw.mode +
# raw.occupancy.steps_columns), NOT at the top level (top level only has the generic label).
d = json.load(open("/tmp/occ_infer.json"))
raw = d.get("raw") or {}
occ = raw.get("occupancy") or {}
mode = raw.get("mode")                       # "live" (GPU) or "replay" (pre-extracted artifacts)
sc = occ.get("steps_columns") or {}
ts = (sc.get("timestamp") or [None])[0]
n = len(sc.get("p_occupy") or [])
print(f"  mode={mode!r}  first_timestamp={ts!r}  steps={n}  label={d.get('label')!r}")
assert mode in ("live", "replay"), f"unexpected raw.mode {mode!r}"
assert n > 0, "no prediction steps in raw.occupancy.steps_columns"
assert ts and "2026" in str(ts), \
    f"timestamp {ts!r} is not a real 2026 date (live: ingest not bound / replay: artifact window?)"
print(f"  ✓ {mode} inference on the real date grid ({n} steps)")
PY

echo "[3/3] POST /infer uniform  (sanity: a second decode mode runs) ..."
curl -fsS -X POST "$BASE/api/usecases/occupancy_classification/infer" \
  -H 'content-type: application/json' -d '{"decode_mode":"uniform"}' -o /dev/null \
  || fail "/infer uniform failed"
echo "  ✓ uniform decode ran"

echo ""
echo "ALL CHECKS PASSED — inference + real date axis + sensor panel are up (mode reported above)."
echo "(For live: confirm GPU with 'nvidia-smi | grep python', validate quality by door_reset AUROC ~0.968."
echo " For replay: no GPU is used — predictions come from the committed/built artifacts, instantly.)"
