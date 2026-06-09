# Occupancy runbook — running both modes (LIVE and REPLAY)

Operational runbook for the `occupancy_classification` usecase. Pull the `feat/occupancy-usecase`
branch and follow one of the two paths below. For the architecture and the sensor-combo semantics this
runbook does **not** re-explain, read:

- `docs/occupancy.md` → **"Sensor combinations (capability-level)"** (the 7 capability types → 127
  subsets, the per-device → capability fold-down, live vs replay combo behavior).
- `docs/occupancy.md` → **"Live rendering — real date axis + the sensor panel"** and **"Running it:
  replay (B) vs live GPU inference (A)"**.
- `docs/occupancy_handoff.md` → maintainer/agent architecture map.

This runbook is the **copy-pasteable operations** layer on top of those.

---

## 1. The two modes at a glance

| | **LIVE** | **REPLAY** |
|---|---|---|
| What runs | the checkpoint, masked, **per request** on a GPU | **pre-extracted** prediction artifacts (parquet) |
| Backend | `LiveBackend` (`occupancy_inference.py`) | `ReplayBackend` (`occupancy_inference.py`) |
| Torch / GPU | **required** (torch env, CUDA) | **none** — pure pandas |
| Launcher | `bash scripts/run_occupancy.sh live` (torch env) | `bash scripts/run_occupancy.sh replay` (torch-free) |
| First combo | slow — a real masked forward (~tens of seconds) | instant (artifact lookup) |
| Repeat combo | instant (cached per `(decode_mode, combo)`) | instant |
| Combos offered | all **127** (`available_combos: powerset`); each is a real masked inference | all **127** if built with `--combo-preds` (real per combo); else full=real + 126 illustrative subsets |
| Config | `configs/occupancy-space.yaml` (`ckpt_path` **set**) | `configs/occupancy-replay.yaml` (no `ckpt_path`) |
| Use it when | demoing real model behavior on real data, comparing combos live | the committed/default path: any teammate pulls and runs, CI, talks/demos |

**The ONE switch.** Live vs replay is decided by exactly one thing — whether `occupancy.ckpt_path` is
set:

- `ckpt_path` **set** → `LiveBackend` → live GPU inference.
- `ckpt_path` **unset** → `ReplayBackend` → torch-free replay (the committed default).

Everything else (the UI, the sensor panel, the date axis, the `/infer` and `/sensors` contracts) is
identical between the two. Health is checked with the **same** script for both modes:
`bash scripts/check_occupancy_live.sh` (it prints `raw.mode == live` or `replay`).

---

## 2. LIVE mode — exact steps

Live runs the real checkpoint masked, on demand, per `(decode_mode, combo)`. Run it on the GPU host,
in a **python env that has torch + the model deps** — the same env you use for the model export. A
torch-free `uv run` venv fails with `No module named 'torch'`.

**Use the stable launcher** — one command, both modes, no flag-assembly and no
`tsfm-playground: command not found` (it runs `python -m tsfm_playground`, auto-installs the package
into the current env if missing, and sets `HF_HUB_OFFLINE` + `PYTHONPATH=$PWD/space_live` for you):

`HF_HOME` and the rest come from the committed `space_live/occupancy_env.sh` (the launcher sources it), so
on the shared mount this is **just**:

```bash
# in the torch env that has CUDA (after git pull — the env file is already filled):
bash scripts/run_occupancy.sh live

# health check (separate shell)
bash scripts/check_occupancy_live.sh    # expect raw.mode == "live", real 2026-04 dates, /sensors 200
```

Equivalent manual form (what the launcher does), if you prefer to run it by hand:

```bash
python -c "import torch; print(torch.cuda.is_available())"     # must print True
python -m pip install -e .                                      # install the playground into THIS env
export HF_HOME=<your-hf-cache-dir>; export HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD/space_live:$PYTHONPATH"
python -m tsfm_playground --config configs/occupancy-space.yaml  # `python -m`, NOT the console script
```

Notes:

- `configs/occupancy-space.yaml` is committed with `ckpt_path` set and `available_combos: powerset`, so
  the UI offers **all 127** capability subsets and **each toggle triggers a real masked forward**. The
  masked wrapper in `space_live/occupancy_live_bindings.py` remaps the
  playground capability ids into the model's id space (humidity `5 → 6`, switch `6 → 10`) before masking,
  then runs the real forward.
- A combo is **slow the first time** (~tens of seconds) and **instant on re-selection** — `LiveBackend`
  caches per `(decode_mode, combo)`.
- The live config's data window is the **TEST** window (`split_start_time`/`split_end_time`,
  `2026-04-20 … 2026-04-26`, ~1849 decision steps). The embedding cache is keyed to this window, so this
  is what makes the load a cache hit rather than a re-extraction.
- Confirm the GPU is actually engaged: `nvidia-smi | grep python` → GPU mem > 0. Validate checkpoint
  quality only by the honest `door_reset` occupancy AUROC (~0.968), never `teacher`/`trivial`.
- The committed `configs/occupancy-space.yaml` points at an internal staging layout. To run against your
  own paths, copy the anonymized template and fill it in:
  `cp configs/occupancy-space.example.yaml configs/occupancy-space.local.yaml` (`*.local.yaml` is
  gitignored), edit the `ckpt_path` + `live_binding` paths, then `--config configs/occupancy-space.local.yaml`.

---

## 3. REPLAY mode — exact steps

Replay serves **pre-extracted** predictions: no GPU, no torch, instant. There are two layers — the
**committed default** (nothing to build) and **your own artifacts** (a two-step build).

### 3a. The committed default (zero build)

`configs/occupancy-replay.yaml` ships with `artifacts_dir` **unset**, so it serves the committed example
artifacts (`src/tsfm_playground/occupancy_demo_artifacts/house_0000`; real checkpoint, test window,
`door_reset` AUROC ~0.968). Just run:

```bash
bash scripts/run_occupancy.sh replay --host 127.0.0.1 --port 7860
bash scripts/check_occupancy_live.sh      # expect raw.mode == "replay", 2026 dates
```

This already IS "pre-extracted predictions" — no GPU step needed.

### 3b. Build your own artifacts — STEP 2 then STEP 3

This is the distinction to keep straight: **STEP 2 PRODUCES predictions on the GPU; STEP 3 CONSUMES them
into artifacts on any machine.** STEP 2 uses the **GPU** (it runs the model forward); STEP 3 is
**torch-free CPU** (pandas only). Both stages, and the live/replay launchers, read host-specific paths
from **one** committed env file (`space_live/occupancy_env.sh`, pre-filled for the shared mount) so each
stage runs with no flags.

#### The env file (already filled for the shared mount)

`space_live/occupancy_env.sh` is committed pre-filled with the team's shared-mount paths, so
**after `git pull` every stage just runs — no setup**. Each script sources it; the `OCC_*`/`HF_HOME`
values are its defaults. If your host layout differs, edit that one file (every `OCC_*` var is documented
inline; `space_live/occupancy_env.example.sh` is the blank template). The same real paths already ship in
`configs/occupancy-space.yaml`, so committing this file adds no new exposure.

#### STEP 2 — model export (GPU host, expensive, requires torch + checkpoint + raw data)

The model export tool (`space_live/export_occupancy_combos.py`, wrapped by
`scripts/export_occupancy_combos.sh`) builds the dataset once, then runs the checkpoint **masked per
`(decode_mode, combo)`** and writes one CSV per combo: `predictions_<mode>__<combo>.csv` (double
underscore separating mode from combo). It drops zero-sensor rows and writes the surviving rows plus a
`timestamp_unix` column so STEP 3 can reindex onto the shared timeline.

Run it in the torch env on the GPU host. With the env file filled, this is zero-arg — the wrapper
expands `$OCC_EXPORT_MODEL_FLAGS` and adds `--modes`/`--combos`/`--out` for you:

```bash
bash scripts/export_occupancy_combos.sh                 # zero-arg; reads space_live/occupancy_env.sh
bash scripts/export_occupancy_combos.sh --overwrite     # extra args pass straight through to the tool
```

The wrapper requires a GPU (it prints a warning if `torch.cuda.is_available()` is False — the model
forward is impractical on CPU for 127×3 combos) and a `python` with torch (it does **not** use `uv`).

What to expect:

- **Cost.** Each combo is a full masked forward over the data window — roughly the cost of one
  decode-mode run (tens of seconds on the GPU). `powerset` over 3 modes is 127 × 3 forwards; it is
  resumable (a `(mode, combo)` whose CSV exists is skipped unless `--overwrite`).
- **Window — keep STEP 2 and STEP 3 on the SAME grid.** The export runs over the FULL CSV you point it
  at; a full-month run is the entire month (`2026-03-26 … 2026-04-26`, ~9172 steps), **larger** than the
  live config's ~1849-step test window. That is fine *as long as the per-combo export and the
  full-combo export you pass to STEP 3 cover the same decision-step grid* — STEP 3 reindexes each
  per-combo curve onto the full-combo timeline by exact `timestamp_unix`. If the two are on different
  windows almost no timestamps match; STEP 3 now **errors** (it refuses to ffill across a non-overlapping
  grid and silently carry wrong-timestamp predictions). Practically: build STEP 3 from the full-combo and
  per-combo exports produced by the SAME data window. (The live mode always shows the test window; a
  full-month replay simply spans more time — they need not match each other, only STEP 2's two exports must.)
- **Self-check — STOP if a combo equals full.** The full combo is exported first per mode and captured as
  the reference; every reduced combo is diff-checked against it on shared timestamps. If a masked combo's
  curve is **identical to the full combo**, the mask had no effect → the tool ERRORs/STOPs (it means the
  checkpoint ignored `sensor_mask`; inspect the model before trusting the export). It also logs per-combo
  occupancy AUROC (subsets should degrade).

#### STEP 3 — artifact build (any machine, torch-free, no GPU, no model)

`scripts/build_occupancy_replay.sh` wraps `scripts/gen_example_occupancy_artifacts.py`. It reads the
per-combo CSVs (from `OCC_COMBO_PREDS_DIR`, threaded in as `--combo-preds`) and writes **real per-combo
deltas**; any combo missing from the export is synthesized, and `meta.json` records `combo_source`
(`real` | `synthesized`) so the provenance is explicit. It produces the parquet deltas + `meta.json` +
the shared timeline + the per-device sensors that the server serves.

With the env file filled, this is zero-arg too — every flag defaults from the `OCC_*` vars
(`--preds`←`OCC_FULL_PREDS_DIR`, `--data`←`OCC_DATA_DIR`, `--out`←`OCC_ARTIFACTS_OUT`,
`--quantize`←`OCC_QUANTIZE`, …), and `--combo-preds` is set to `OCC_COMBO_PREDS_DIR` automatically **when
that dir exists** (giving the real per-combo build):

```bash
bash scripts/build_occupancy_replay.sh                 # zero-arg; reads space_live/occupancy_env.sh
bash scripts/build_occupancy_replay.sh --quantize float16    # any explicit flag still overrides the env
```

This step uses **no GPU and no model** — plain python (it falls back from `uv` to `python` if `uv` is not
on PATH), pandas only. `--out` may be either the parent dir (it appends `house_0000`) or the
`house_0000` dir itself.

#### Serve the built artifacts

Point `configs/occupancy-replay.yaml` at the artifacts (still no `ckpt_path` → replay), then run:

```bash
# either edit the config:
#   occupancy.artifacts_dir: "<artifacts-parent-or-house-dir>/house_0000"
# or use the env override:
export TSFM_OCC_ARTIFACTS_DIR=<artifacts-parent-or-house-dir>/house_0000

bash scripts/run_occupancy.sh replay --host 127.0.0.1 --port 7860
bash scripts/check_occupancy_live.sh      # raw.mode == "replay"
```

### 3c. Lightweight path (quick demo, no per-combo export)

For a fast demo where you do not need real per-combo curves, build with **no per-combo export present**.
Then the full combo is a real prediction and the 126 subsets are an **illustrative variation** of it (not
per-combo model outputs). Fine for UI/perf demos; switch to the per-combo build before drawing any
conclusions from subset differences. Get this either by leaving `OCC_COMBO_PREDS_DIR` unset/non-existent
(the wrapper then skips `--combo-preds` automatically) or by passing the paths explicitly:

```bash
bash scripts/build_occupancy_replay.sh \
  --preds   <full-combo export dir> \
  --data    <raw merged CSV dir> \
  --ingest  space_live/occupancy_real_ingest.py \
  --quantize float16 \
  --out     <artifacts-parent-or-house-dir>
```

---

## 4. Quantization quality

`build_occupancy_replay.sh --quantize` controls the dtype of the probability deltas. The replay reader
(`load_delta_frame`) is dtype-aware, so every choice round-trips:

| `--quantize` | Resolution | Size | Use |
|---|---|---|---|
| `uint8` | 256 levels (~0.004) | smallest | tightest artifact size when precision is not critical |
| `float16` | ~3 decimal digits | ~2 bytes/value | **clean** curve; recommended when committing in-repo |
| `float32` (**script default**) | the model's **exact** native precision | 4 bytes/value | **lossless** — matches the model output bit-for-bit |
| `float64` | full double | 8 bytes/value | rarely needed; double the size for no visible gain |

The `build_occupancy_replay.sh` default is **`float32`** (`OCC_QUANTIZE`, the lossless high-quality build).
Size trade-off: a full-month, 127-combo, 3-mode build is the low **tens of MB** at `float16`, ~2× that at
`float32`.

**Recommendation:** keep **`float32`** when the artifacts live on a shared mount (exact precision, no git
bloat); pass **`--quantize float16`** when you want to commit them in-repo (clean and small enough to ship).
(The historical committed example was built at `uint8`; rebuild with the real per-combo export to upgrade it.)

---

## 5. Team distribution

Two distribution shapes, picked per artifact size / precision need:

- **Committed artifacts (portable, pull-and-run).** `configs/occupancy-replay.yaml` with `artifacts_dir`
  **unset** serves the committed example artifacts. Any teammate pulls the branch and runs replay with
  zero setup — no GPU, no shared mount, no build. This is the default and the recommended path for
  demos, CI, and onboarding. Keep these `float16` so they stay small.
- **Shared-mount artifacts dir (large / high precision).** For full-month, `float32`, or many-house
  artifacts that are too large to commit, build them once (STEP 2 + STEP 3) onto a shared mount and set
  `occupancy.artifacts_dir` (or `TSFM_OCC_ARTIFACTS_DIR`) to `<shared-mount>/.../house_0000`. The whole
  team mounts the same path and runs replay against it. Still no `ckpt_path` → still torch-free replay.

In all cases the committed playground stays **torch-free and replay-default**; live is opt-in via
`occupancy.ckpt_path`.

---

## 6. Troubleshooting

| Symptom | Cause | Resolution |
|---|---|---|
| `No module named 'torch'` when launching live | live launched in the torch-free `uv` venv | Run live with `tsfm-playground` in the **torch** env (`python -m pip install -e .` there), **not** `uv run`. |
| `uv: command not found` during STEP 3 build | `uv` not on PATH on the GPU/export host | None needed — `build_occupancy_replay.sh` falls back to plain `python` automatically; or set `PYTHON=<python>` to pick the interpreter. |
| Import resolves to the wrong module / shadowing | a local module name collides on `sys.path` | Ensure `PYTHONPATH="$PWD/space_live:$PYTHONPATH"` is set **for live only**; do not put the model source root ahead of the playground package. |
| `make_model` not found / wrong builder | the inference stack exposes `make_model_from_yaml`, not `make_model` | The export tool already tries `make_model` first and falls back to `make_model_from_yaml` + `load_checkpoint`; if you wrote a custom path, build via `make_model_from_yaml(base_yaml)`. |
| `ValueError: Each sample must contain at least one valid sensor` | a narrow combo (e.g. `{switch}`) leaves steps with zero surviving sensors | Expected for narrow masks; the export tool drops zero-sensor rows before the forward and writes only valid rows (with `timestamp_unix`). Re-run the export — do not hand-edit. |
| `check_occupancy_live.sh` reports no mode / KeyError | reading occupancy fields at the top level | The occupancy fields are **nested** under `raw` (`raw.mode`, `raw.occupancy.steps_columns`), not top level. The committed script already reads them there — re-pull `scripts/check_occupancy_live.sh`. |
| Live `/sensors` returns 422 | `sensors_fn` / `ingest` bindings not on PATH | Set `PYTHONPATH="$PWD/space_live:$PYTHONPATH"` so `occupancy_live_bindings` resolves; the occupancy curve still renders without it, only the sensor sub-panel 422s. |
| A reduced combo's curve == the full combo (export STOPs) | the checkpoint ignored `sensor_mask` | Stop and inspect the model — do not ship an export where masking had no effect. |

---

### Quality gates (run before declaring work done)

```bash
uv run ruff check .
uv run pytest tests/ -q          # torch-free; occupancy coverage in tests/test_occupancy.py
node --test tests_js/*.test.js
```
