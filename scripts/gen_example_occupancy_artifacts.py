"""Generate SYNTHETIC, anonymized example occupancy replay artifacts (schema v2).

No model / torch / real data -- placeholder fixtures so the committed replay demo + UI run
model-free. NOT model output; the good-checkpoint, test-period artifacts are swapped in later
(data gate, internal).

The synthetic timeline spans the REAL test-period window (default below) on a 300s grid so the
internal real-data swap maps onto the same x-axis. Sensor combos are the FULL powerset of the same
7 capabilities (type-ids 0..6) the real pipeline uses, so the swap needs no combo remapping.

Schema v2 layout under <out>/:
  meta.json            schema_version=2 + house / sensors / decode_modes / combos / sensor_stats
  timeline.parquet     the mode/combo-invariant columns, stored ONCE
  deltas_<mode>_<combo>.parquet  per-(mode,combo) probability columns (uint8 by default)
  sensors.parquet      shared per-house input sensor signals (one column per capability)

Run (defaults = full 127-combo powerset x 3 modes, the test-period window, uint8 deltas):
  uv run python scripts/gen_example_occupancy_artifacts.py
  uv run python scripts/gen_example_occupancy_artifacts.py --start "2026-04-20 15:14:00" \
      --end "2026-04-26 21:21:00" --quantize uint8 --combos powerset

See docs/occupancy.md for the architecture + extension guide.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from tsfm_playground.occupancy_artifacts import (
    EVENT_NAMES,
    SCHEMA_VERSION,
    SensorInfo,
    combo_key,
    save_delta_frame,
    save_sensor_frame,
    save_shared_timeline,
    write_meta,
)

DEFAULT_OUT = Path("src/tsfm_playground/occupancy_demo_artifacts/house_0000")
HOUSE_ID = "house_0000"
DECODE_MODES = ["door_reset", "rolling", "uniform"]
STEP_SECONDS = 300
SECONDS_PER_DAY = 24 * 3600
# Real test-period window (synthetic spans it so the real-data swap aligns on the same grid).
DEFAULT_START = "2026-04-20 15:14:00"
DEFAULT_END = "2026-04-26 21:21:00"

# The 7 capabilities (type-ids 0..6) + device counts the real pipeline uses (15 devices total).
# Keep this mapping identical to the real precompute so swapping real artifacts needs no remapping.
SENSORS = [
    SensorInfo(0, "motion", "Motion", 3),
    SensorInfo(1, "contact", "Contact", 2),
    SensorInfo(2, "temperature", "Temperature", 4),
    SensorInfo(3, "power", "Power", 1),
    SensorInfo(4, "energy", "Energy", 1),
    SensorInfo(5, "humidity", "Humidity", 2),
    SensorInfo(6, "switch", "Switch", 2),
]
ALL_IDS = [s.type_id for s in SENSORS]


def _parse_unix(text: str) -> int:
    dt = datetime.strptime(text, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


def _load_local_module(path: Path):
    """Dynamically import a LOCAL (gitignored) module by file path, so the optional real-data ingest
    (and its source-data schema) lives there, never in this committed script."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("_occ_real_ingest", str(path))
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"could not load local ingest module: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ground_truth(unix: np.ndarray, rng: np.random.Generator):
    """A plausible MULTI-DAY home occupancy rhythm aligned to WALL-CLOCK hours (overnight +
    evening + occasional midday), robust to a non-midnight start. enter at each run start, leave at
    each end. Mode/combo-invariant (the shared timeline)."""
    n = len(unix)
    dt = pd.to_datetime(unix, unit="s")
    hour = dt.hour.to_numpy() + dt.minute.to_numpy() / 60.0
    day = ((unix - unix[0]) // SECONDS_PER_DAY).astype(int)
    n_days = int(day.max()) + 1

    occ = (hour < 7.5) | (hour >= 22.5)  # overnight, clock-based
    evening = rng.random(n_days) < 0.85
    midday = rng.random(n_days) < 0.40
    ev_lo, ev_hi = 18 + rng.uniform(-1, 1, n_days), 21.5 + rng.uniform(-1, 1, n_days)
    md_lo, md_hi = 12 + rng.uniform(-1, 1, n_days), 13.5 + rng.uniform(-1, 1, n_days)
    for d in range(n_days):
        same_day = day == d
        if evening[d]:
            occ |= same_day & (hour >= ev_lo[d]) & (hour < ev_hi[d])
        if midday[d]:
            occ |= same_day & (hour >= md_lo[d]) & (hour < md_hi[d])

    y_state = occ.astype(int)
    door = np.zeros(n, dtype=float)
    y_event = np.zeros(n, dtype=int)
    diff = np.diff(np.concatenate(([0], y_state, [0])))
    for i in np.where(diff == 1)[0]:        # rising edge -> enter
        if i < n:
            door[i] = 1.0
            y_event[i] = 2
    for i in np.where(diff == -1)[0]:       # falling edge -> leave
        idx = min(i, n - 1)
        door[idx] = 1.0
        y_event[idx] = 1
    for _ in range(max(1, n // 400)):       # a few no-state-change contact blips ('other' door)
        k = int(rng.integers(0, n))
        if door[k] < 0.5:
            door[k] = 1.0
    return y_state, door, y_event


def _timeline_frame(unix, y_state, door, y_event):
    ts = pd.to_datetime(unix, unit="s").strftime("%Y-%m-%d %H:%M:%S")
    return pd.DataFrame(
        {
            "timestamp": ts,
            "timestamp_unix": unix.astype("int64"),
            "house_id": HOUSE_ID,
            "y_state": y_state,
            "y_event": y_event,
            "y_event_name": [EVENT_NAMES[e] for e in y_event],
            "door_event_exists": door,
            "sample_kind": np.where(door > 0.5, "door", "stay"),
        }
    )


def _delta_frame(y_state, door, y_event, mode, combo_noise, rng):
    n = len(y_state)
    base = np.where(y_state == 1, 0.82, 0.14).astype(float)
    p = base + rng.normal(0.0, 0.06 + combo_noise, n)
    if mode == "door_reset":
        p[door > 0.5] = 0.5                      # circuit-breaker reset at door events
    elif mode == "rolling":
        p = 0.7 * p + 0.3 * np.roll(p, 1)        # laggy online filter, never reset
    elif mode == "uniform":
        p = np.full(n, 0.5) + rng.normal(0.0, 0.02, n)  # sensor-only, no prior
    p_occupy = np.clip(p, 0.001, 0.999)
    p_enter = np.clip(np.where(y_event == 2, 0.70, 0.05) + rng.normal(0.0, 0.02, n), 0.001, 0.95)
    p_leave = np.clip(np.where(y_event == 1, 0.70, 0.05) + rng.normal(0.0, 0.02, n), 0.001, 0.95)
    p_stay = np.clip(1.0 - p_enter - p_leave, 0.001, 0.999)
    total = p_stay + p_leave + p_enter
    return pd.DataFrame(
        {
            "p_occupy": p_occupy,
            "p_stay": p_stay / total,
            "p_leave": p_leave / total,
            "p_enter": p_enter / total,
        }
    )


def _sensor_frame(unix, y_state, door, rng, sensors=None):
    """Synthetic per-DEVICE input signals correlated with occupancy (for the sensor panel).

    One column per device (motion_1, motion_2, ..., contact_1, ...) matching the SENSORS
    config so the UI device-toggle rows render correctly. Devices within the same
    capability share the same base signal; the column naming follows the
    ``<capability>_<ordinal>`` convention the rest of the pipeline expects.
    """
    n = len(unix)
    occ = y_state.astype(float)
    dt = pd.to_datetime(unix, unit="s")
    tod = np.sin((dt.hour.to_numpy() + dt.minute.to_numpy() / 60.0) * 2 * np.pi / 24.0)
    power = np.clip(occ * 1.8 + 0.3 + rng.normal(0, 0.15, n), 0.0, None)
    # per-capability base signals - state caps (contact, switch) are clean binary so rising edges
    # land exactly on door rows; analog caps keep their natural variation.
    cap_signals = {
            "motion": np.clip(occ * 0.7 + door * 0.3 + rng.normal(0, 0.08, n), 0.0, 1.0),
            "contact": np.clip(door + rng.normal(0, 0.02, n), 0.0, 1.0),
            "temperature": 21.0 + occ * 1.5 + tod * 2.0 + rng.normal(0, 0.2, n),
            "power": power,
            "energy": np.cumsum(power) * STEP_SECONDS / 3600.0,
            "humidity": 45.0 + occ * 5.0 + rng.normal(0, 1.0, n),
            "switch": (occ + rng.normal(0, 0.1, n) > 0.6).astype(float),
    }
    cols: dict[str, np.ndarray] = {"timestamp_unix": unix.astype("int64")}
    for s in sensors or SENSORS:
        base_signal = cap_signals.get(s.capability)
        for di in range(s.device_count):
            cols[f"{s.capability}_{di + 1}"] = base_signal
    return pd.DataFrame(cols)



def _combos(kind: str) -> list[tuple[int, ...]]:
    if kind == "powerset":
        return [c for r in range(1, len(ALL_IDS) + 1) for c in combinations(ALL_IDS, r)]
    out = [tuple(ALL_IDS)]
    out += [tuple(t for t in ALL_IDS if t != k) for k in ALL_IDS]
    return out


_REAL_COMBO_PROB_COLS = ["p_occupy", "p_stay", "p_leave", "p_enter"]


def _load_real_combo_delta(combo_dir: Path, mode: str, ck: str,
                           timeline_unix: np.ndarray) -> pd.DataFrame | None:
    """Read one per-combo real-model export CSV (predictions_<mode>__<ck>.csv) and return a delta
    frame aligned 1:1 to the shared timeline grid, or None if the CSV is absent.

    Alignment: the exporter writes a `timestamp_unix` column. We reindex the CSV onto the
    timeline's unix grid so a combo whose masked run dropped some samples (teacher/uniform drop
    no-valid-sensor rows) still produces a full-length delta; gaps are forward/back-filled on the
    probability columns (a held-last-prediction, never GT). The honest defaults (door_reset/rolling)
    keep all rows, so this fill is a safety net, not the common case. Generic: no platform strings,
    only the schema-v2 columns + the '__' combo file convention."""
    csv_path = combo_dir / f"predictions_{mode}__{ck}.csv"
    if not csv_path.exists():
        return None
    df = pd.read_csv(csv_path)
    missing = [c for c in _REAL_COMBO_PROB_COLS if c not in df.columns]
    if missing:
        raise SystemExit(f"{csv_path} is missing prob columns {missing}; "
                         "re-run export_occupancy_combos.py")
    if "timestamp_unix" not in df.columns:
        # no key to align on -- only safe when row counts already match the timeline exactly
        if len(df) != len(timeline_unix):
            raise SystemExit(f"{csv_path} has {len(df)} rows but timeline has "
                             f"{len(timeline_unix)} and no timestamp_unix to align on")
        return df[_REAL_COMBO_PROB_COLS].reset_index(drop=True).astype("float64")
    src = df.set_index(df["timestamp_unix"].astype("int64"))[_REAL_COMBO_PROB_COLS]
    src = src[~src.index.duplicated(keep="last")]
    tl = np.asarray(timeline_unix, dtype="int64")
    # Guard the silent-wrong-curve trap. A real per-combo export drops only its zero-sensor rows, so
    # its timestamps are a SUBSET of the timeline's grid (each written row lines up exactly). A
    # WRONG GRID (a different cadence) lands almost none of its rows on the grid; ffill/bfill would
    # then carry wrong-timestamp values silently. Check the fraction of per-combo rows that land on
    # the grid -- but only among rows WITHIN the timeline's time SPAN, so deliberately WINDOWING a
    # full-month export down to a test-window timeline (rows outside it are dropped by the reindex)
    # is NOT mistaken for a wrong grid. ~1 = same grid (a real drop or a window); ~0 = a wrong grid.
    idx = src.index.to_numpy()
    if len(tl):
        in_span = idx[(idx >= tl.min()) & (idx <= tl.max())]
    else:
        in_span = idx[:0]
    in_tl = float(np.isin(in_span, tl).mean()) if len(in_span) else 0.0
    if in_tl < 0.99:
        raise SystemExit(
            f"{csv_path}: only {in_tl:.1%} of its in-window rows match a timeline timestamp_unix. "
            "The per-combo export must share the --from-real-preds export's sampling grid "
            "(re-run it over the same grid). Refusing to ffill a non-overlapping grid."
        )
    aligned = src.reindex(tl)
    aligned = aligned.ffill().bfill()
    if aligned.isna().any().any():  # still empty -> nothing to fill from; refuse silent zeros
        raise SystemExit(f"{csv_path} produced an all-NaN column after timeline alignment")
    return aligned.reset_index(drop=True).astype("float64")


def _write_real_artifacts(out: Path, art: dict, quantize: str, combos_kind: str, seed: int,
                          combo_preds_dir: Path | None = None) -> None:
    """Write committed schema-v2 artifacts from the REAL-model export.

    timeline + per-mode probs + per-device sensors. Generic: operates only on the anonymized
    dict the local ingest returns (no platform strings).

    When ``combo_preds_dir`` is given (--from-real-combo-preds), each (mode, combo) delta is taken
    from the REAL per-combo masked-model CSV when present (predictions_<mode>__<combo_key>.csv);
    combos with no CSV FALL BACK to the rng-synthesis below, and meta.json records a
    ``combo_source`` map {mode: {combo_key: 'real'|'synthesized'}} so the UI/answer can be honest
    about which served combo is a true masked output vs a placeholder."""
    for stale in list(out.glob("predictions_*.parquet")) + list(out.glob("deltas_*.parquet")):
        stale.unlink()
    unix = art["unix"]
    n = len(unix)
    save_shared_timeline(art["timeline"], out / "timeline.parquet")
    sensor_df = art["sensor_df"]
    # alignment guard: the sensor frame must share the timeline grid row-by-row, and door events
    # near the window end must have landed (the legacy uniform-bin bug shifted sensors one row
    # earlier per inserted door row and left the tail flat) — fail the build loudly instead of
    # shipping misaligned artifacts.
    if len(sensor_df) != n or not np.array_equal(
        sensor_df["timestamp_unix"].to_numpy(), np.asarray(unix, dtype="int64")
    ):
        raise SystemExit(
            "alignment guard: sensors timestamp grid != timeline grid (row-by-row mismatch)")
    tl = art["timeline"]
    if "door_event_exists" in tl.columns and float(tl["door_event_exists"].tail(50).sum()) > 0:
        state_cols = [c for c in sensor_df.columns
                      if c.rsplit("_", 1)[0] in ("motion", "contact", "switch")]
        tail = sensor_df[state_cols].tail(50).to_numpy() if state_cols else np.ones(1)
        tail_sum = float(np.abs(tail).sum())
        if tail_sum == 0.0:
            raise SystemExit(
                "alignment guard: door events exist in the final 50 rows but every state-cap "
                "sensor cell is flat there (uniform-bin starvation signature)")
    save_sensor_frame(sensor_df, out / "sensors.parquet")
    combos = _combos(combos_kind)
    rng = np.random.default_rng(seed + 2)
    written = 0
    combo_source: dict[str, dict[str, str]] = {}
    n_real = n_synth = 0
    for mode, base in art["mode_probs"].items():
        bp = base["p_occupy"].to_numpy()
        combo_source[mode] = {}
        for ids in combos:
            ck = combo_key(set(ids), set(ALL_IDS))
            drop = len(ALL_IDS) - len(ids)
            real_delta = (_load_real_combo_delta(combo_preds_dir, mode, ck, unix)
                          if combo_preds_dir is not None else None)
            if real_delta is not None:
                delta = real_delta
                combo_source[mode][ck] = "real"
                n_real += 1
            elif drop <= 0:
                # FULL combo with no per-combo CSV -> the full real curve from --from-real-preds.
                delta = base
                combo_source[mode][ck] = "real"
                n_real += 1
            else:  # reduced combo, no real CSV: the real full curve + a small synthetic variation
                delta = pd.DataFrame({
                    "p_occupy": np.clip(bp + rng.normal(0.0, 0.01 * drop, n), 0.001, 0.999),
                    "p_stay": base["p_stay"], "p_leave": base["p_leave"],
                    "p_enter": base["p_enter"],
                })
                combo_source[mode][ck] = "synthesized"
                n_synth += 1
            save_delta_frame(delta, out / f"deltas_{mode}_{ck}.parquet", dtype=quantize)
            written += 1
    if combo_preds_dir is not None:
        synth_keys = sorted({ck for m in combo_source.values()
                             for ck, src in m.items() if src == "synthesized"})
        print(f"combo sources: {n_real} real, {n_synth} synthesized")
        if synth_keys:
            print(f"  synthesized combos (no real CSV found in {combo_preds_dir}): {synth_keys}")
    sensor_stats = {
        c: {"min": float(sensor_df[c].min()), "max": float(sensor_df[c].max())}
        for c in sensor_df.columns if c != "timestamp_unix"
    }
    write_meta(
        out / "meta.json", house_id=HOUSE_ID, decode_modes=list(art["mode_probs"].keys()),
        sensors=art["sensors_eff"], combos=[list(c) for c in combos],
        schema_version=SCHEMA_VERSION, quantization=quantize, steps=n,
        window={"start": str(art["timeline"]["timestamp"].iloc[0]),
                "end": str(art["timeline"]["timestamp"].iloc[-1])},
        has_sensors=True, predictions_source=art["predictions_source"],
        sensor_stats=sensor_stats, sensor_device_map=art["device_capability"],
        combo_source=combo_source,
    )
    print(
        f"wrote REAL artifacts: timeline + sensors + {written} deltas + meta.json to {out} "
        f"(steps={n}, modes={len(art['mode_probs'])}, combos={len(combos)}, "
        f"predictions={art['predictions_source']}, quantize={quantize}, "
        f"combo_preds={'yes' if combo_preds_dir is not None else 'no'})"
    )


def _apply_window(art: dict, window_start: str | None, window_end: str | None) -> None:
    """Trim a REAL-export artifact dict to a [window_start, window_end] UTC date range, IN PLACE.

    Carves a sub-period replay (e.g. the test window 2026-04-20..26) out of a full-period export
    WITHOUT re-running the GPU export: the shared timeline + sensors + per-mode curves keep only the
    in-window steps, and the per-combo reindex (onto the trimmed timeline) then auto-windows every
    combo. Each bound accepts a whole DATE ('YYYY-MM-DD') or an exact UTC TIME
    ('YYYY-MM-DD HH:MM:SS'); a date-only end spans the whole day, a timed end is inclusive of that
    exact second -- so '2026-04-20 15:14:50'..'2026-04-26 21:21:41' reproduces the committed test
    window."""
    from datetime import datetime, timezone

    def _bound(text: str, end: bool) -> int:
        text = text.strip()
        try:                                                   # exact UTC time
            dt = datetime.strptime(text, "%Y-%m-%d %H:%M:%S")
            tick = 1                                            # end inclusive of that second
        except ValueError:                                     # whole UTC day
            dt = datetime.strptime(text, "%Y-%m-%d")
            tick = 86400                                       # end inclusive of the whole day
        u = int(dt.replace(tzinfo=timezone.utc).timestamp())
        return u + tick if end else u                          # start = inclusive of this instant

    unix = np.asarray(art["unix"], dtype="int64")
    lo = _bound(window_start, False) if window_start else int(unix.min())
    hi = _bound(window_end, True) if window_end else int(unix.max()) + 1
    mask = (unix >= lo) & (unix < hi)
    if not mask.any():
        raise SystemExit(
            f"--window [{window_start} .. {window_end}] selected 0 of {len(unix)} exported steps. "
            "Check the dates fall inside the exported period (UTC)."
        )
    art["unix"] = unix[mask]
    art["timeline"] = art["timeline"][mask].reset_index(drop=True)
    art["mode_probs"] = {m: df[mask].reset_index(drop=True) for m, df in art["mode_probs"].items()}
    sdf = art["sensor_df"]
    su = sdf["timestamp_unix"].to_numpy().astype("int64")
    art["sensor_df"] = sdf[(su >= lo) & (su < hi)].reset_index(drop=True)
    print(f"window [{window_start or 'export-start'} .. {window_end or 'export-end'}]: "
          f"{len(unix)} -> {int(mask.sum())} steps")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Generate synthetic occupancy replay artifacts (v2)."
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--start", type=str, default=DEFAULT_START, help="window start (UTC)")
    parser.add_argument("--end", type=str, default=DEFAULT_END, help="window end (UTC)")
    parser.add_argument("--steps", type=int, default=None, help="override: number of 300s steps")
    parser.add_argument("--quantize", choices=["uint8", "float16", "float32", "float64"],
                        default="uint8")
    parser.add_argument("--combos", choices=["powerset", "leave-one-out"], default="powerset")
    parser.add_argument("--modes", nargs="+", default=DECODE_MODES)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--from-real", type=Path, default=None, help="LOCAL dir with the real CSVs")
    parser.add_argument("--real-module", type=Path, default=None,
                        help="LOCAL ingest module for --from-real (gitignored)")
    parser.add_argument("--from-real-preds", type=Path, default=None,
                        help="LOCAL dir of real-model export CSVs (real preds, not GT-proxy)")
    parser.add_argument("--from-real-combo-preds", type=Path, default=None,
                        help="LOCAL dir of PER-COMBO real-model export CSVs "
                             "(predictions_<mode>__<combo>.csv from export_occupancy_combos.py). "
                             "Writes a REAL delta for every combo with a CSV; combos with no CSV "
                             "fall back to the rng-synthesis used by --from-real-preds, and "
                             "meta.json records a combo_source map (real vs synthesized).")
    parser.add_argument("--window-start", type=str, default=None,
                        help="UTC 'YYYY-MM-DD' or 'YYYY-MM-DD HH:MM:SS': keep steps on/after this; "
                             "carve a test window out of a full-period export, no re-export.")
    parser.add_argument("--window-end", type=str, default=None,
                        help="UTC 'YYYY-MM-DD' (whole day) or 'YYYY-MM-DD HH:MM:SS' (that second), "
                             "inclusive: keep steps on/before this. Pairs with --window-start.")
    args = parser.parse_args(argv)

    if args.from_real_preds is not None:  # REAL-model predictions path (uses the export's own grid)
        if args.from_real is None or args.real_module is None:
            raise SystemExit("--from-real-preds requires --from-real <csv dir> and --real-module")
        ingest = _load_local_module(args.real_module)
        art = ingest.build_real_artifacts(args.from_real, args.from_real_preds, SENSORS)
        if args.window_start or args.window_end:
            _apply_window(art, args.window_start, args.window_end)
        args.out.mkdir(parents=True, exist_ok=True)
        # --from-real-combo-preds upgrades the per-combo deltas from rng-synthesis to real masked
        # predictions; the FULL-combo path (--from-real-preds) supplies timeline + sensors + the
        # full curve, so the two flags compose.
        _write_real_artifacts(args.out, art, args.quantize, args.combos, args.seed,
                              combo_preds_dir=args.from_real_combo_preds)
        return

    start_unix = _parse_unix(args.start)
    if args.steps is not None:
        n = int(args.steps)
    else:
        n = int((_parse_unix(args.end) - start_unix) // STEP_SECONDS) + 1
    unix = start_unix + np.arange(n) * STEP_SECONDS

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    for stale in list(out.glob("predictions_*.parquet")) + list(out.glob("deltas_*.parquet")):
        stale.unlink()  # clear any previous (v1 or v2) prediction files before regenerating

    sensors_eff = SENSORS
    predictions_source = "synthetic"
    if args.from_real is not None:
        if args.real_module is None:
            raise SystemExit("--from-real requires --real-module <local ingest module path>")
        ingest = _load_local_module(args.real_module)
        y_state, door, y_event, sensor_df, sensors_eff = ingest.build_from_real(
            args.from_real, unix, SENSORS
        )
        predictions_source = "gt_proxy_placeholder"  # no model -- p_occupy is a GT proxy
    else:
        y_state, door, y_event = _ground_truth(unix, np.random.default_rng(args.seed))
        sensor_df = _sensor_frame(unix, y_state, door, np.random.default_rng(args.seed + 1), sensors_eff)
    save_shared_timeline(_timeline_frame(unix, y_state, door, y_event), out / "timeline.parquet")
    save_sensor_frame(sensor_df, out / "sensors.parquet")
    sensor_stats = {
        c: {"min": float(sensor_df[s.capability].min()), "max": float(sensor_df[s.capability].max())}
        for c in sensor_df.columns if c != "timestamp_unix"
    }

    combos = _combos(args.combos)
    rng = np.random.default_rng(args.seed + 2)
    written = 0
    for mode in args.modes:
        for ids in combos:
            drop = len(ALL_IDS) - len(ids)
            combo_noise = 0.0 if drop <= 0 else 0.02 + 0.01 * drop
            delta = _delta_frame(y_state, door, y_event, mode, combo_noise, rng)
            ck = combo_key(set(ids), set(ALL_IDS))
            save_delta_frame(delta, out / f"deltas_{mode}_{ck}.parquet", dtype=args.quantize)
            written += 1

    # Build per-device -> capability type_id map (motion_1 -> 0, contact_1 -> 1, ...)
    device_capability: dict[str, int] = {}
    for s in sensors_eff:
        for di in range(s.device_count):
            device_capability[f"{s.capability}_{di + 1}"] = s.type_id
    write_meta(
        out / "meta.json",
        house_id=HOUSE_ID,
        decode_modes=list(args.modes),
        sensors=sensors_eff,
        combos=[list(c) for c in combos],
        schema_version=SCHEMA_VERSION,
        quantization=args.quantize,
        steps=n,
        window={"start": args.start, "end": args.end if args.steps is None else None},
        has_sensors=True,
        predictions_source=predictions_source,
        sensor_stats=sensor_stats,
        sensor_device_map=device_capability,
    )
    print(
        f"wrote timeline + sensors + {written} deltas + meta.json to {out} "
        f"(steps={n}, combos={len(combos)}, modes={len(args.modes)}, quantize={args.quantize}, "
        f"predictions={predictions_source}, "
        f"window={args.start}..{args.end if args.steps is None else f'+{n}steps'})"
    )


if __name__ == "__main__":
    main()
