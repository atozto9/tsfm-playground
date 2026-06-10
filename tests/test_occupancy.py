"""M0 tests for the occupancy data-artifact layer (torch-free, no model files, base deps only)."""
import json

import pandas as pd
import pytest

from tsfm_playground import occupancy_artifacts as oa


def _load_gen():
    """Import the script-side replay generator (it imports the playground; numpy/pandas only)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "_gen_artifacts", "scripts/gen_example_occupancy_artifacts.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_apply_window_carves_exact_subperiod():
    """The replay window filter: an exact UTC time range trims a full-period artifact to the
    in-window steps (the committed test window is built this way), end-INCLUSIVE, arrays aligned; a
    whole-day date range keeps more. Locks the window-reproduces-the-committed-grid invariant."""
    import numpy as np

    gen = _load_gen()
    t0 = 1776698090  # 2026-04-20 15:14:50 UTC (the committed test-window start)
    test_u = np.arange(t0, t0 + 1849 * 300, 300, dtype="int64")          # a 1849-step test block
    morning = np.arange(t0 - 184 * 300, t0, 300, dtype="int64")     # earlier "full export" rows
    full = np.concatenate([morning, test_u])

    def _art(u):
        m = len(u)
        return {
            "unix": u.copy(),
            "timeline": pd.DataFrame({"timestamp_unix": u, "y_state": np.zeros(m, int)}),
            "sensor_df": pd.DataFrame({"timestamp_unix": u, "motion_1": np.zeros(m)}),
            "mode_probs": {"door_reset": pd.DataFrame({"p_occupy": np.zeros(m)})},
        }

    end_str = pd.to_datetime(int(test_u[-1]), unit="s", utc=True).strftime("%Y-%m-%d %H:%M:%S")
    a = _art(full)
    gen._apply_window(a, "2026-04-20 15:14:50", end_str)
    assert len(a["unix"]) == 1849
    assert np.array_equal(a["unix"], test_u)                              # exact, end-inclusive
    assert len(a["timeline"]) == len(a["sensor_df"]) == 1849              # all arrays aligned
    assert len(a["mode_probs"]["door_reset"]) == 1849
    # one second past the end drops the last step (no off-by-one the other way)
    end_excl = pd.to_datetime(int(test_u[-1]) - 1, unit="s", utc=True).strftime("%Y-%m-%d %H:%M:%S")
    a2 = _art(full)
    gen._apply_window(a2, "2026-04-20 15:14:50", end_excl)
    assert len(a2["unix"]) == 1848
    # whole-day date bounds keep the early-morning rows too (-> more than the timed window)
    b = _art(full)
    gen._apply_window(b, "2026-04-20", "2026-04-26")
    assert len(b["unix"]) > 1849
    # an empty window is a clear error, not a silent zero-row artifact
    with pytest.raises(SystemExit):
        gen._apply_window(_art(full), "2030-01-01", "2030-01-02")


def _frame(n: int = 6) -> pd.DataFrame:
    """A deterministic tiny SampleFrame for tests."""
    return pd.DataFrame(
        {
            "p_occupy": [0.1, 0.9, 0.4, 0.6, 0.2, 0.8][:n],
            "y_state": [0, 1, 0, 1, 0, 1][:n],
            "y_event": [0, 2, 0, 1, 0, 0][:n],
            "pred_state": [0, 0, 0, 0, 0, 0][:n],  # deliberately wrong -> validate recomputes
            "door_event_exists": [0, 1, 0, 0, 1, 0][:n],
            "p_stay": [0.8, 0.1, 0.7, 0.3, 0.6, 0.2][:n],
            "p_leave": [0.1, 0.1, 0.2, 0.5, 0.2, 0.1][:n],
            "p_enter": [0.1, 0.8, 0.1, 0.2, 0.2, 0.7][:n],
        }
    )


def test_validate_recomputes_pred_state_and_synthesizes_unix():
    v = oa.validate_sample_frame(_frame())
    assert list(v["pred_state"]) == [0, 1, 0, 1, 0, 1]
    assert "timestamp_unix" in v.columns
    assert list(v["timestamp_unix"]) == list(range(6))


def test_validate_rejects_bad_inputs():
    bad = _frame()
    bad.loc[0, "p_occupy"] = float("nan")
    with pytest.raises(ValueError):
        oa.validate_sample_frame(bad)

    over = _frame()
    over.loc[0, "p_occupy"] = 1.5
    with pytest.raises(ValueError):
        oa.validate_sample_frame(over)

    bad_state = _frame()
    bad_state.loc[0, "y_state"] = 2
    with pytest.raises(ValueError):
        oa.validate_sample_frame(bad_state)

    with pytest.raises(ValueError):
        oa.validate_sample_frame(_frame(0))  # empty

    missing = _frame().drop(columns=["door_event_exists"])
    with pytest.raises(ValueError):
        oa.validate_sample_frame(missing)


def test_frame_to_columns_nan_inf_to_none_and_json_safe():
    f = _frame()
    f["p_stay"] = [0.8, 0.1, float("inf"), 0.3, float("nan"), 0.2]
    cols = oa.frame_to_columns(f)
    assert cols["p_stay"][2] is None  # inf -> None
    assert cols["p_stay"][4] is None  # nan -> None
    assert len(cols["p_occupy"]) == 6
    json.dumps(cols)  # raises if any value is not JSON-serializable


def test_roundtrip_parquet(tmp_path):
    p = tmp_path / "predictions_door_reset_all.parquet"
    oa.save_sample_frame(_frame(), p)
    g = oa.load_sample_frame(p)
    assert len(g) == 6
    assert list(g["pred_state"]) == [0, 1, 0, 1, 0, 1]


def test_combo_key_roundtrip():
    all_ids = {0, 1, 2, 3}
    assert oa.combo_key(None, all_ids) == "all"
    assert oa.combo_key({0, 1, 2, 3}, all_ids) == "all"
    assert oa.combo_key({2, 0}, all_ids) == "0-2"
    assert oa.parse_combo_key("0-2", all_ids) == frozenset({0, 2})
    assert oa.parse_combo_key("all", all_ids) == frozenset(all_ids)


def test_filter_x_range():
    v = oa.validate_sample_frame(_frame())  # timestamp_unix 0..5
    f = oa.filter_x_range(v, (1, 3))
    assert list(f["timestamp_unix"]) == [1, 2, 3]
    assert oa.filter_x_range(v, None) is v


def test_write_meta(tmp_path):
    sensors = [oa.SensorInfo(0, "motion", "Motion", 2), oa.SensorInfo(1, "contact", "Contact", 1)]
    mp = tmp_path / "meta.json"
    oa.write_meta(
        mp,
        house_id="house_0000",
        decode_modes=["door_reset"],
        sensors=sensors,
        combos=[[0, 1], [0]],
    )
    meta = json.loads(mp.read_text())
    assert meta["house_id"] == "house_0000"
    assert meta["sensors"][0]["capability"] == "motion"
    assert meta["decode_modes"] == ["door_reset"]


def test_run_occupancy_inference_replay(tmp_path):
    from tsfm_playground.occupancy_inference import run_occupancy_inference
    from tsfm_playground.schemas import OccupancyInferenceRequest

    sensors = [oa.SensorInfo(0, "motion", "Motion", 1), oa.SensorInfo(1, "contact", "Contact", 1)]
    oa.write_meta(
        tmp_path / "meta.json",
        house_id="house_0000",
        decode_modes=["door_reset", "rolling"],
        sensors=sensors,
        combos=[[0, 1], [0]],
    )
    oa.save_sample_frame(_frame(), tmp_path / "predictions_door_reset_all.parquet")
    oa.save_sample_frame(_frame(), tmp_path / "predictions_door_reset_0.parquet")

    resp = run_occupancy_inference(
        OccupancyInferenceRequest(decode_mode="door_reset"), artifacts_dir=tmp_path
    )
    assert resp.label in ("occupied", "unoccupied")
    assert 0.0 <= resp.confidence <= 1.0
    assert resp.mode == "replay"
    assert resp.house_id == "house_0000"
    assert len(resp.steps_columns["p_occupy"]) == 6
    assert resp.metrics["door_event_count"] == 2
    assert resp.active_combo == [0, 1]
    json.dumps(resp.model_dump())  # the whole response must be JSON-safe

    # a single-capability combo that was not precomputed -> KeyError (becomes 404 upstream)
    with pytest.raises(KeyError):
        run_occupancy_inference(
            OccupancyInferenceRequest(sensor_type_ids=[1], decode_mode="door_reset"),
            artifacts_dir=tmp_path,
        )


def test_occupancy_request_validators():
    from pydantic import ValidationError

    from tsfm_playground.schemas import OccupancyInferenceRequest

    with pytest.raises(ValidationError):
        OccupancyInferenceRequest(decode_mode="bogus")
    with pytest.raises(ValidationError):
        OccupancyInferenceRequest(sensor_type_ids=[])
    # teacher/trivial are valid modes (reference, GT-leak) but allowed to be requested
    assert OccupancyInferenceRequest(decode_mode="teacher").decode_mode == "teacher"


def test_run_occupancy_inference_packaged_artifacts():
    from tsfm_playground.occupancy_inference import DEFAULT_ARTIFACTS_DIR, run_occupancy_inference
    from tsfm_playground.schemas import OccupancyInferenceRequest

    if not (DEFAULT_ARTIFACTS_DIR / "meta.json").exists():
        pytest.skip("packaged example artifacts not generated")
    resp = run_occupancy_inference(OccupancyInferenceRequest(decode_mode="door_reset"))
    assert resp.steps_columns["p_occupy"]
    assert resp.available_combos
    assert resp.metrics["step_count"] > 0
    json.dumps(resp.model_dump())


def test_run_occupancy_usecase_orchestrator():
    from tsfm_playground.occupancy_usecase import run_occupancy_usecase
    from tsfm_playground.schemas import OccupancyUsecaseRequest

    resp = run_occupancy_usecase(OccupancyUsecaseRequest(decode_mode="door_reset"))
    assert resp.usecase_id == "occupancy_classification"
    assert resp.title == "재실/부재 분류"
    assert resp.kind == "classification"
    assert resp.status in ("ok", "warning")
    assert 0.0 <= resp.confidence <= 1.0
    assert resp.text_description.startswith("[참고]")
    assert "현재 상태는" not in resp.text_description
    assert "재실 확률은" not in resp.text_description
    assert "높습니다" not in resp.text_description
    assert "문 열림 이벤트에서" not in resp.text_description
    assert "[참고] Ground truth와 비교했을 때 재실 판단 정확도" in resp.text_description
    assert "\n" not in resp.text_description
    assert "door_reset" not in resp.text_description
    assert "디코드" not in resp.text_description
    assert "AUROC" not in resp.text_description
    assert resp.raw["occupancy"]["steps_columns"]["p_occupy"]
    assert resp.raw["llm_prompt"]["user"]["facts"]["scenario"] == "home_occupancy_classification"
    json.dumps(resp.model_dump())  # whole UsecaseResponse JSON-safe


def test_occupancy_prompt_marks_gt_as_non_evidence():
    from tsfm_playground.occupancy_prompt import build_occupancy_llm_prompt

    prompt = build_occupancy_llm_prompt(
        house_id="house_0000",
        label="occupied",
        confidence=0.8,
        decode_mode="door_reset",
        metrics={
            "active_sensor_count": 7,
            "door_event_count": 2,
            "occupancy_accuracy": 0.97,
            "auroc": 0.98,
        },
        events=[{"event": "enter"}, {"event": "leave"}],
        sensors=[{"capability": "motion"}],
        active_combo=[0],
    )
    facts = prompt["user"]["facts"]
    assert facts["scenario"] == "home_occupancy_classification"
    assert "GT" in facts["decision_boundary"]["note"]
    assert any("GT" in guard for guard in facts["reasoning_guardrails"])
    assert facts["exact_output_values"]["status_label"] == "재실"
    assert facts["exact_output_values"]["enter_events"] == "1건"
    assert facts["exact_output_values"]["leave_events"] == "1건"
    assert "decode_mode" not in facts["exact_output_values"]
    assert "[참고]" in prompt["user"]["instruction"]
    assert "현재 상태" in prompt["user"]["output_contract"]["must_not_include"]
    assert "재실 확률" in prompt["user"]["output_contract"]["must_not_include"]
    assert "문 열림 이벤트" in prompt["user"]["output_contract"]["must_not_include"]
    assert prompt["user"]["output_contract"]["must_copy_exact_values"] == ["accuracy"]
    assert "AUROC" in prompt["user"]["output_contract"]["must_not_include"]
    assert "door_reset" in prompt["user"]["output_contract"]["must_not_include"]
    assert "디코드" in prompt["user"]["output_contract"]["must_not_include"]
    assert "decode_mode" not in prompt["user"]["output_contract"]["must_copy_exact_values"]
    assert "auroc" not in prompt["user"]["output_contract"]["must_copy_exact_values"]
    assert "active_sensor_count" not in prompt["user"]["output_contract"]["must_copy_exact_values"]
    assert "door_event_count" not in prompt["user"]["output_contract"]["must_copy_exact_values"]


def test_run_occupancy_from_usecase_request_returns_none_without_options():
    from tsfm_playground.occupancy_usecase import run_occupancy_from_usecase_request
    from tsfm_playground.schemas import TimeSeriesIn, UsecaseRequest

    req = UsecaseRequest(series=[TimeSeriesIn(name="motion", values=[1.0, 2.0, 3.0])], horizon=2)
    assert run_occupancy_from_usecase_request(req) is None


def test_api_occupancy_infer(client):
    resp = client.post(
        "/api/usecases/occupancy_classification/infer", json={"decode_mode": "door_reset"}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["usecase_id"] == "occupancy_classification"
    assert body["title"] == "재실/부재 분류"
    assert body["kind"] == "classification"
    assert body["raw"]["occupancy"]["steps_columns"]["p_occupy"]
    assert body["raw"]["occupancy"]["decode_mode"] == "door_reset"
    assert all(metric["label"] != "디코딩 모드" for metric in body["metrics"])

    bad = client.post(
        "/api/usecases/occupancy_classification/infer", json={"decode_mode": "bogus"}
    )
    assert bad.status_code == 422  # pydantic rejects unknown decode_mode

    # the committed example ships the FULL powerset, so any sensor combination runs (no UI 404)
    combo = client.post(
        "/api/usecases/occupancy_classification/infer",
        json={"decode_mode": "door_reset", "sensor_type_ids": [0, 1]},
    )
    assert combo.status_code == 200
    assert combo.json()["raw"]["occupancy"]["active_combo"] == [0, 1]
    assert len(body["raw"]["occupancy"]["available_combos"]) == 127  # 2^7 - 1

    motion_only = client.post(
        "/api/usecases/occupancy_classification/infer",
        json={"decode_mode": "door_reset", "sensor_type_ids": [0]},
    )
    assert motion_only.status_code == 200
    motion_body = motion_only.json()
    assert motion_body["raw"]["occupancy"]["active_combo"] == [0]
    assert (
        motion_body["raw"]["occupancy"]["metrics"]["occupancy_accuracy"]
        != body["raw"]["occupancy"]["metrics"]["occupancy_accuracy"]
    )
    assert motion_body["text_description"] != body["text_description"]


def test_api_occupancy_infer_stream(client):
    # M1: the single `usecase` event was replaced by ready -> step(*N) -> summary; `done` stays.
    resp = client.post(
        "/api/usecases/occupancy_classification/infer/stream",
        json={"decode_mode": "door_reset"},
    )
    assert resp.status_code == 200
    text = resp.text
    assert '"usecase"' not in text  # the old single-shot event is gone
    assert '"ready"' in text and '"step"' in text and '"summary"' in text and '"done"' in text


def test_api_occupancy_infer_stream_chunks_reassemble_done(client):
    """M1 chunked replay stream: assert event ORDER (ready -> step* -> summary -> done) and that
    concatenating step.columns per key REASSEMBLES the done payload's steps_columns. Torch-free."""
    import sys

    resp = client.post(
        "/api/usecases/occupancy_classification/infer/stream",
        json={"decode_mode": "door_reset"},
    )
    assert resp.status_code == 200
    assert "torch" not in sys.modules  # replay path must never import torch

    events = [json.loads(line) for line in resp.text.strip().splitlines() if line.strip()]
    kinds = [e["event"] for e in events]

    # ORDER: ready before any step; >=1 step; summary after the last step; done is last.
    assert kinds[-1] == "done"
    assert "ready" in kinds and "summary" in kinds
    first_ready = kinds.index("ready")
    first_step = kinds.index("step")
    last_step = len(kinds) - 1 - kinds[::-1].index("step")
    summary_idx = kinds.index("summary")
    assert first_ready < first_step
    assert kinds.count("step") >= 1
    assert last_step < summary_idx < len(kinds) - 1  # summary after last step, before done

    ready = events[first_ready]
    steps = [e for e in events if e["event"] == "step"]
    done = events[-1]
    steps_columns = done["response"]["raw"]["occupancy"]["steps_columns"]

    n_total = ready["n_total"]
    assert n_total > 0
    # contiguous, non-overlapping chunks covering [0, n_total)
    assert steps[0]["i0"] == 0
    assert sum(s["n"] for s in steps) == n_total
    cursor = 0
    for s in steps:
        assert s["i0"] == cursor
        cursor += s["n"]
    assert cursor == n_total

    # reassemble EVERY streamed per-step key and match the authoritative done payload exactly
    streamed_keys = set(steps[0]["columns"].keys())
    assert "p_occupy" in streamed_keys and "timestamp_unix" in streamed_keys
    for key in streamed_keys:
        reassembled = []
        for s in steps:
            reassembled.extend(s["columns"][key])
        assert reassembled == steps_columns[key], key
        assert len(reassembled) == n_total

    # ready summary fields agree with the payload
    assert ready["decode_mode"] == "door_reset"
    assert ready["has_ts"] is True
    summary = events[summary_idx]
    assert summary["label"] == done["response"]["label"]
    assert summary["decode_mode"] == "door_reset"
    assert summary["text_description"] == done["response"]["text_description"]


def test_fake_llm_generates_occupancy_text():
    from tsfm_playground.llm import FakeTextGenerator
    from tsfm_playground.occupancy_prompt import build_occupancy_llm_prompt

    prompt = build_occupancy_llm_prompt(
        house_id="house_0000",
        label="occupied",
        confidence=0.82,
        decode_mode="door_reset",
        metrics={
            "active_sensor_count": 7,
            "door_event_count": 3,
            "occupancy_accuracy": 0.97,
            "auroc": 0.98,
        },
        events=[{"event": "enter"}],
        sensors=[{"capability": "motion"}],
        active_combo=[0],
    )
    text = FakeTextGenerator().generate(prompt)
    assert isinstance(text, str) and text.strip()
    assert "현재 상태는 재실" not in text
    assert "재실 확률은 82.0%입니다" not in text
    assert "높습니다" not in text
    assert "door_reset" not in text
    assert "디코드" not in text
    assert "\n" not in text
    assert "문 열림 이벤트에서 귀가 1건, 외출 0건" not in text
    assert "[참고] Ground truth와 비교했을 때 재실 판단 정확도는 97.0%" in text
    assert "AUROC" not in text


def test_auroc_known_values():
    from tsfm_playground.occupancy_inference import _auroc

    assert _auroc([0.1, 0.2, 0.3, 0.9, 0.95], [0, 0, 0, 1, 1]) == 1.0  # perfect separation
    assert _auroc([0.9, 0.8, 0.7, 0.1, 0.05], [0, 0, 0, 1, 1]) == 0.0  # reversed
    assert _auroc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]) == 0.5  # full tie via average ranks
    assert _auroc([0.5, 0.5, 0.1, 0.9], [0, 1, 0, 1]) == 0.875  # partial tie at boundary
    assert _auroc([0.1, 0.2, 0.3], [0, 0, 0]) is None  # single class -> None
    assert _auroc([0.1, 0.2, 0.3], [1, 1, 1]) is None


def test_run_occupancy_from_usecase_request_happy_path(tmp_path):
    from tsfm_playground.occupancy_usecase import run_occupancy_from_usecase_request
    from tsfm_playground.schemas import TimeSeriesIn, UsecaseRequest

    sensors = [oa.SensorInfo(0, "motion", "Motion", 1), oa.SensorInfo(1, "contact", "Contact", 1)]
    oa.write_meta(
        tmp_path / "meta.json",
        house_id="house_0000",
        decode_modes=["door_reset"],
        sensors=sensors,
        combos=[[0, 1]],
    )
    oa.save_sample_frame(_frame(), tmp_path / "predictions_door_reset_all.parquet")

    req = UsecaseRequest(
        series=[TimeSeriesIn(name="motion", values=[1.0, 2.0, 3.0])],
        horizon=2,
        model_options={"occupancy": {"decode_mode": "door_reset", "x_range": [1, 3]}},
    )
    resp = run_occupancy_from_usecase_request(req, artifacts_dir=tmp_path)
    assert resp is not None
    assert resp.usecase_id == "occupancy_classification"
    # x_range [1, 3] over timestamp_unix 0..5 -> exactly 3 steps reach inference
    assert resp.raw["occupancy"]["metrics"]["step_count"] == 3


def test_api_occupancy_infer_teacher_unavailable(client):
    resp = client.post(
        "/api/usecases/occupancy_classification/infer", json={"decode_mode": "teacher"}
    )
    # teacher/trivial are GT-leak reference modes, not in replay artifacts -> 422 not 404
    assert resp.status_code == 422


def test_api_occupancy_infer_stream_emits_error_event(client):
    # teacher is a GT-leak reference mode not shipped in replay -> in-band error event (422)
    resp = client.post(
        "/api/usecases/occupancy_classification/infer/stream",
        json={"decode_mode": "teacher"},
    )
    assert resp.status_code == 200  # the stream stays 200; the error is in-band
    events = [json.loads(line) for line in resp.text.strip().splitlines() if line.strip()]
    errors = [e for e in events if e.get("event") == "error"]
    assert errors and errors[0].get("status_code") == 422
    assert not any(e.get("event") == "done" for e in events)


def test_occupancy_settings_config_parsing():
    import pytest

    from tsfm_playground.config import Settings, _coerce_occupancy

    # default -> packaged replay (no torch, no config needed)
    assert Settings().occupancy.artifacts_dir is None
    assert Settings().occupancy.default_house_id == "house_0000"

    occ = _coerce_occupancy(
        {"ckpt_path": "/m/best.pt", "chronos_model_path": "/m/chronos", "device": "cpu"}
    )
    assert occ.ckpt_path == "/m/best.pt"
    assert occ.chronos_model_path == "/m/chronos"
    assert occ.device == "cpu"
    assert occ.artifacts_dir is None  # untouched keys keep defaults

    with pytest.raises(ValueError):
        _coerce_occupancy(["not", "a", "mapping"])


def test_occupancy_settings_live_fields_and_env_override(monkeypatch):
    """P11-M1: the live-only knobs parse from YAML, and TSFM_OCC_<FIELD> env WINS over YAML."""
    from tsfm_playground.config import OccupancySettings, _coerce_occupancy

    # clean env -> live fields default to None / replay-safe values
    for k in ("TSFM_OCC_CKPT_PATH", "TSFM_OCC_DATA_DIR", "TSFM_OCC_ADAPTER_MODULE"):
        monkeypatch.delenv(k, raising=False)
    d = OccupancySettings()
    assert (d.adapter_module, d.data_dir, d.split_result_path, d.house_id) == (None,) * 4
    assert d.adapter_isolated is False and d.live_timeout_s == 600.0

    occ = _coerce_occupancy(
        {
            "ckpt_path": "/yaml/best.pt",
            "adapter_module": "occ_adapter",
            "data_dir": "/yaml/data",
            "split_result_path": "/yaml/split.json",
            "house_id": "house_0000",
            "adapter_isolated": True,
            "live_timeout_s": 120.0,
        }
    )
    assert occ.adapter_module == "occ_adapter"
    assert occ.data_dir == "/yaml/data" and occ.split_result_path == "/yaml/split.json"
    assert occ.adapter_isolated is True and occ.live_timeout_s == 120.0

    # env WINS over YAML for the path-like fields (swap a checkpoint/dataset without editing files)
    monkeypatch.setenv("TSFM_OCC_CKPT_PATH", "/env/other.pt")
    monkeypatch.setenv("TSFM_OCC_DATA_DIR", "/env/data")
    occ2 = _coerce_occupancy({"ckpt_path": "/yaml/best.pt", "data_dir": "/yaml/data"})
    assert occ2.ckpt_path == "/env/other.pt"  # env beats YAML
    assert occ2.data_dir == "/env/data"


def test_replay_backend_v2_reconstruct(tmp_path):
    """Schema v2: ReplayBackend loads a shared timeline + quantized deltas and reconstructs."""
    from tsfm_playground.occupancy_inference import run_occupancy_inference
    from tsfm_playground.schemas import OccupancyInferenceRequest

    full = _frame()  # timeline cols (y_state/y_event/door) + the prob columns (delta)
    oa.save_shared_timeline(full, tmp_path / "timeline.parquet")
    oa.save_delta_frame(full, tmp_path / "deltas_door_reset_all.parquet")
    oa.save_delta_frame(full, tmp_path / "deltas_door_reset_0.parquet")
    oa.write_meta(
        tmp_path / "meta.json",
        house_id="house_0000",
        decode_modes=["door_reset"],
        sensors=[
            oa.SensorInfo(0, "motion", "Motion", 1),
            oa.SensorInfo(1, "contact", "Contact", 1),
        ],
        combos=[[0, 1], [0]],
        schema_version=2,
        quantization="uint8",
    )
    resp = run_occupancy_inference(
        OccupancyInferenceRequest(decode_mode="door_reset"), artifacts_dir=tmp_path
    )
    assert resp.mode == "replay"
    assert len(resp.steps_columns["p_occupy"]) == 6
    # uint8-quantized p_occupy reconstructs within tolerance (1/255 ~ 0.004)
    recon = resp.steps_columns["p_occupy"]
    expected = _frame()["p_occupy"].tolist()
    assert all(abs(r - s) <= 0.01 for r, s in zip(recon, expected, strict=True))
    json.dumps(resp.model_dump())  # whole response JSON-safe


def test_api_occupancy_sensors(client):
    """GET /sensors returns PER-DEVICE signals (one column per device, grouped by capability)."""
    resp = client.get("/api/usecases/occupancy_classification/sensors")
    assert resp.status_code == 200
    body = resp.json()
    assert body["house_id"] == "house_0000"
    # per-device labels (motion_1, motion_2, ...) -- NOT capability-aggregated
    assert "motion_1" in body["devices"]
    assert "motion" not in body["devices"]
    assert "timestamp_unix" not in body["devices"]
    assert body["capabilities"] == body["devices"]  # back-compat alias
    # device -> capability type_id map (motion devices fold to capability 0)
    assert body["device_capability"].get("motion_1") == 0
    assert len(body["columns"]["motion_1"]) == body["step_count"] > 0
    assert "motion_1" in body["sensor_stats"]
    # F1 regression guard: motion must NOT be saturated (was ~0.85 under the old max+ffill bug)
    motion = body["columns"]["motion_1"]
    assert sum(motion) / len(motion) < 0.5


def test_run_occupancy_sensors_missing_raises_keyerror(tmp_path):
    """A v1 (no-sensor) artifact set -> get_sensors raises KeyError (-> 404)."""
    import pytest

    from tsfm_playground.occupancy_inference import run_occupancy_sensors

    full = _frame()
    oa.save_sample_frame(full, tmp_path / "predictions_door_reset_all.parquet")
    oa.write_meta(
        tmp_path / "meta.json",
        house_id="house_0000",
        decode_modes=["door_reset"],
        sensors=[oa.SensorInfo(0, "motion", "Motion", 1)],
        combos=[[0]],
    )
    with pytest.raises(KeyError):
        run_occupancy_sensors(artifacts_dir=tmp_path)


# === Input-Series upload (P7-M3): torch-free parse + Tier-1 stub + anonymization rejection ===
def test_occupancy_upload_parse_long_to_frame():
    from tsfm_playground.ts_parsing import parse_occupancy_upload

    csv = (
        b"time,device,capability,value\n"
        b"2026-04-20 15:14:00,motion_1,motion,active\n"
        b"2026-04-20 15:19:00,motion_1,motion,inactive\n"
        b"2026-04-20 15:24:00,temperature_1,temperature,21.4\n"
    )
    r = parse_occupancy_upload("up.csv", csv)
    assert r["format"] == "long"
    cols = set(r["sensor_frame"].columns)
    assert "timestamp_unix" in cols
    assert "motion_1" in cols and "temperature_1" in cols


def test_occupancy_upload_rejects_unanonymized():
    import pytest

    from tsfm_playground.ts_parsing import FileParseError, parse_occupancy_upload

    unknown_cap = b"time,device,capability,value\n2026-04-20 15:14:00,lidar_1,lidar,1\n"
    bad_label = b"time,device,capability,value\n2026-04-20 15:14:00,Sensor_1,motion,1\n"
    for bad in (unknown_cap, bad_label):
        with pytest.raises(FileParseError):
            parse_occupancy_upload("up.csv", bad)


def test_api_occupancy_infer_with_upload_stub(client):
    """A valid anonymized upload -> Tier-1 stub (torch-free): sensors + a flat timeline."""
    csv = (
        b"time,device,capability,value\n"
        b"2026-04-20 15:14:00,motion_1,motion,active\n"
        b"2026-04-20 15:19:00,motion_1,motion,inactive\n"
        b"2026-04-20 15:24:00,temperature_1,temperature,21.4\n"
    )
    resp = client.post(
        "/api/usecases/occupancy_classification/infer-with-upload",
        files={"file": ("up.csv", csv, "text/csv")},
        data={"decode_mode": "door_reset"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["prediction_source"] == "stub"
    assert body["has_predictions"] is False
    assert len(body["steps_columns"]["p_occupy"]) == 3
    caps = [s["capability"] for s in body["sensors"]]
    assert "motion" in caps and "temperature" in caps
    assert "motion_1" in body["sensor_columns"]


def test_api_occupancy_infer_with_upload_rejects_bad(client):
    bad = b"time,device,capability,value\n2026-04-20 15:14:00,lidar_1,lidar,1\n"
    resp = client.post(
        "/api/usecases/occupancy_classification/infer-with-upload",
        files={"file": ("up.csv", bad, "text/csv")},
    )
    assert resp.status_code == 422


# === P11-M2: the config-named LiveBackend adapter seam (torch-free; a FAKE adapter, no model) ===
def _fake_adapter_module():
    """An in-process, torch-free OccupancyLiveAdapter (the SampleFrame + sensor payloads)."""
    import types

    m = types.ModuleType("fake_occ_adapter")
    n = 6
    grid = [1_777_000_000 + i * 300 for i in range(n)]

    def predict(*, ckpt_path, data_paths, decode_mode, sensor_type_ids,
                device, chronos_model_path, cache_dir):
        return {
            "house_id": "house_0000",
            "columns": {  # NOTE: pred_state intentionally omitted -> LiveBackend derives it
                "p_occupy": [0.1, 0.9, 0.2, 0.8, 0.95, 0.3],
                "y_state": [0, 1, 0, 1, 1, 0],
                "y_event": [0, 2, 0, 0, 1, 0],
                "door_event_exists": [0.0, 1.0, 0.0, 0.0, 1.0, 0.0],
                "p_stay": [0.8, 0.1, 0.7, 0.6, 0.2, 0.7],
                "p_leave": [0.1, 0.1, 0.2, 0.2, 0.7, 0.2],
                "p_enter": [0.1, 0.8, 0.1, 0.2, 0.1, 0.1],
                "pred_event_name": ["stay", "enter", "stay", "stay", "leave", "stay"],
                "timestamp_unix": grid,
            },
            "sensors": [
                {"type_id": 0, "capability": "motion", "display_name": "Motion",
                 "device_count": 1, "devices": ["motion_1"]},
                {"type_id": 1, "capability": "contact", "display_name": "Contact",
                 "device_count": 1, "devices": ["contact_1"]},
            ],
            "available_decode_modes": ["door_reset", "rolling"],
            "available_combos": [[0, 1], [0]],
        }

    def sensors(*, ckpt_path, data_paths, device=None):
        return {
            "house_id": "house_0000",
            "columns": {"timestamp_unix": grid, "motion_1": [0, 1, 0, 1, 1, 0],
                        "contact_1": [0, 1, 0, 0, 1, 0]},
            "device_capability": {"motion_1": 0, "contact_1": 1},
            "sensor_stats": {"motion_1": {"min": 0, "max": 1}},
        }

    m.predict = predict
    m.sensors = sensors
    return m


def test_live_backend_seam_with_fake_adapter(monkeypatch):
    """The committed LiveBackend imports the config-NAMED adapter, maps its payload onto the SAME
    OccupancyInferenceResponse the replay path serves -- all torch-free (no model)."""
    import sys

    from tsfm_playground.occupancy_inference import run_occupancy_inference, run_occupancy_sensors
    from tsfm_playground.schemas import OccupancyInferenceRequest

    monkeypatch.setitem(sys.modules, "fake_occ_adapter", _fake_adapter_module())

    resp = run_occupancy_inference(
        OccupancyInferenceRequest(decode_mode="door_reset"),
        ckpt_path="/models/best.pt", adapter_module="fake_occ_adapter",
    )
    assert resp.mode == "live"
    assert resp.label in ("occupied", "unoccupied")
    assert len(resp.steps_columns["p_occupy"]) == 6
    assert resp.steps_columns["pred_state"] == [0, 1, 0, 1, 1, 0]  # derived from p_occupy >= 0.5
    assert resp.metrics["auroc"] == 1.0
    assert sorted(map(tuple, resp.available_combos)) == [(0,), (0, 1)]
    assert resp.available_decode_modes == ["door_reset", "rolling"]
    json.dumps(resp.model_dump())  # JSON-safe

    sresp = run_occupancy_sensors(ckpt_path="/models/best.pt", adapter_module="fake_occ_adapter")
    assert "motion_1" in sresp.devices and "contact_1" in sresp.devices
    assert sresp.device_capability["contact_1"] == 1
    assert sresp.sensor_stats.get("motion_1", {}).get("max") == 1
    json.dumps(sresp.model_dump())

    assert "torch" not in sys.modules  # the committed live seam never imports torch


def test_live_backend_adapter_absent_or_missing_raises():
    """ckpt set but no adapter -> NotImplementedError (-> 422); a bogus module -> RuntimeError."""
    import pytest

    from tsfm_playground.occupancy_inference import LiveBackend

    no_adapter = LiveBackend(ckpt_path="/m/best.pt", adapter_module=None)
    with pytest.raises(NotImplementedError):
        no_adapter.get_predictions(decode_mode="door_reset")
    with pytest.raises(NotImplementedError):
        no_adapter.get_sensors()

    bogus = LiveBackend(ckpt_path="/m/best.pt", adapter_module="no_such_occ_adapter_xyz")
    with pytest.raises(RuntimeError):
        bogus.get_predictions(decode_mode="door_reset")


def test_api_occupancy_infer_live_adapter_absent_returns_422():
    """A config-gated live deploy with ckpt_path but no adapter -> /infer returns 422 (not 500)."""
    from fastapi.testclient import TestClient

    from tsfm_playground.app import create_app
    from tsfm_playground.config import (
        BackendSettings,
        OccupancySettings,
        ServerSettings,
        Settings,
    )

    settings = Settings(
        server=ServerSettings(),
        backend=BackendSettings(name="fake"),
        occupancy=OccupancySettings(ckpt_path="/models/best.pt", adapter_module=None),
    )
    with TestClient(create_app(settings)) as client:
        resp = client.post(
            "/api/usecases/occupancy_classification/infer",
            json={"decode_mode": "door_reset"},
        )
        assert resp.status_code == 422


# === P12: the committed config-driven live adapter (occupancy_live_adapter) — torch-free ===
def test_live_adapter_imports_torch_free_and_maps_columns():
    """The committed config-driven adapter imports with base deps only (torch is lazy) and maps an
    infer payload -> the SampleFrame columns without any model/torch."""
    import sys

    from tsfm_playground import occupancy_live_adapter as la

    assert "torch" not in sys.modules  # committed module must import torch-free

    payload = {
        "p_occupy": [0.1, 0.9, 0.2], "p_stay": [0.8, 0.1, 0.7],
        "p_leave": [0.1, 0.1, 0.2], "p_enter": [0.1, 0.8, 0.1],
        "y_state": [0, 1, 0], "y_event": [0, 2, 0],
        "door_event_exists": [0.0, 1.0, 0.0], "previous_p_occupy_input": [0.5, 0.5, 0.5],
    }
    cols = la._map_columns({}, payload, None)
    assert cols["pred_state"] == [0, 1, 0]          # derived from p_occupy >= 0.5
    assert cols["pred_event_name"] == ["stay", "enter", "stay"]   # 3-class argmax
    assert cols["sample_kind"] == ["stay", "door", "stay"]        # door_event_exists > 0.5
    assert "torch" not in sys.modules

    # real timestamps fold in when provided
    cols2 = la._map_columns({}, payload, [1_777_000_000, 1_777_000_300, 1_777_000_600])
    assert cols2["timestamp_unix"][0] == 1_777_000_000 and "timestamp" in cols2


def test_live_adapter_requires_a_binding():
    """No binding (the committed default) -> a clear RuntimeError, never a crash; torch-free."""
    import pytest

    from tsfm_playground import occupancy_live_adapter as la

    with pytest.raises(RuntimeError):
        la._extract_binding({})           # no data_paths['binding']
    with pytest.raises(NotImplementedError):
        la.sensors(ckpt_path="/x", data_paths={"binding": {"model_module": "m"}})  # no sensors_fn


def test_live_backend_threads_live_binding_into_data_paths():
    """LiveBackend stuffs occupancy.live_binding into data_paths['binding'] for the adapter."""
    from tsfm_playground.occupancy_inference import LiveBackend

    b = LiveBackend(
        ckpt_path="/m/best.pt",
        adapter_module="tsfm_playground.occupancy_live_adapter",
        live_binding={"model_module": "m", "model_class": "C"},
    )
    assert b.data_paths["binding"]["model_class"] == "C"


def test_occupancy_settings_live_binding_defaults_empty():
    """live_binding defaults to {} (replay-safe) and parses from YAML."""
    from tsfm_playground.config import OccupancySettings, _coerce_occupancy

    assert OccupancySettings().live_binding == {}
    occ = _coerce_occupancy({"ckpt_path": "/m.pt", "live_binding": {"model_module": "m"}})
    assert occ.live_binding == {"model_module": "m"}


def test_live_adapter_sensor_registry_combo_override():
    """available_combos defaults to the full set; a masking-capable binding can override it."""
    from tsfm_playground import occupancy_live_adapter as la

    class _Cfg:  # a data-config without active_sensor_type_ids -> full known set
        pass

    sensors, combos = la._sensor_registry({}, _Cfg())
    assert combos == [[0, 1, 2, 3, 4, 5, 6]]                 # default: one full combo
    assert {s["capability"] for s in sensors} >= {"motion", "contact", "switch"}

    _, combos2 = la._sensor_registry({"available_combos": [[0], [0, 1]]}, _Cfg())
    assert combos2 == [[0], [0, 1]]                  # binding override (masking-capable model)


# === P15-M3: the LIVE per-step streaming seam (torch-free; a FAKE stream_fn drives predict_stream)
# These exercise the WHOLE live stream path -- run_occupancy_usecase_stream -> LiveBackend.
# stream_predictions -> adapter.stream -> the real predict_stream column mapper -> the bound
# stream_fn -- with NO torch, NO model. The bound stream_fn is opaque/injected; the committed code
# only knows the adapter's stream() contract. ``rec`` counts rows the fake actually yielded so a
# cancelled run can assert it stopped BEFORE emitting all N (server dropped the conn mid-decode).
def _fake_endpoint_streaming_adapter(name: str, *, n_rows: int, rec: dict,
                                     self_check_cancel: bool = False):
    """A torch-free OccupancyLiveAdapter whose stream() drives the REAL predict_stream with a fake,
    config-BOUND stream_fn (an opaque ``module:attr`` ref, exactly like a live binding). The fake
    stream_fn yields ``n_rows`` per-step row dicts. With ``self_check_cancel=False`` it ignores
    should_cancel and lets predict_stream's own between-steps break stop it (-> a cancelled stream
    ends with NO ("final"), so the endpoint emits no ``done``)."""
    import types

    from tsfm_playground import occupancy_live_adapter as la

    m = types.ModuleType(name)
    rec.setdefault("yielded", 0)

    def stream_fn(model, loader, dev, *, should_cancel=None, mode=None, **kwargs):
        for i in range(n_rows):
            if self_check_cancel and should_cancel is not None and should_cancel():
                return
            rec["yielded"] += 1
            yield {
                "p_occupy": 0.30 + 0.04 * i,
                "p_stay": 0.50, "p_leave": 0.40, "p_enter": 0.10,
                "y_state": i % 2,
                "door_event_exists": 1.0 if i == 2 else 0.0,
            }

    def stream(*, ckpt_path, data_paths, decode_mode, sensor_type_ids, device,
               chronos_model_path, cache_dir, should_cancel=None):
        # Build the opaque binding the adapter reads -- stream_fn is a "module:attr" ref, never an
        # import-time symbol. chunk_rows small so the test sees several ("step",...) chunks.
        binding = dict((data_paths or {}).get("binding") or {})
        binding["stream_fn"] = f"{name}:stream_fn"
        binding["__decode_mode__"] = decode_mode
        binding.setdefault("stream_chunk_rows", 3)
        for kind, body in la.predict_stream(
            binding, object(), object(), "cpu",
            sensor_type_ids=sensor_type_ids, timestamps=None, should_cancel=should_cancel,
        ):
            if kind == "final":
                yield ("final", la._wrap_predict_payload(binding, data_paths, body, None))
            else:
                yield (kind, body)

    def predict(**_kw):  # _load_adapter requires these callables to exist; stream path skips them
        raise NotImplementedError("fake streaming adapter is stream-only")

    def sensors(**_kw):
        raise NotImplementedError("fake streaming adapter is stream-only")

    m.stream_fn = stream_fn
    m.stream = stream
    m.predict = predict
    m.sensors = sensors
    stream_fn.__module__ = name  # so "module:attr" import resolves to this in-process module
    return m


def _occupancy_live_client(adapter_name: str):
    """A TestClient whose occupancy usecase is config-gated to the LIVE path (ckpt_path set) pointed
    at an injected fake adapter -- no model, no torch."""
    from fastapi.testclient import TestClient

    from tsfm_playground.app import create_app
    from tsfm_playground.config import (
        BackendSettings,
        ForecastSettings,
        OccupancySettings,
        ServerSettings,
        Settings,
    )

    settings = Settings(
        server=ServerSettings(),
        backend=BackendSettings(name="fake"),
        forecast=ForecastSettings(horizon=6, quantiles=[0.1, 0.5, 0.9], max_horizon=6),
        occupancy=OccupancySettings(
            ckpt_path="/models/best.pt", adapter_module=adapter_name, live_binding={},
        ),
    )
    return TestClient(create_app(settings))


@pytest.fixture(autouse=True)
def _clear_live_backends():
    """P15-M4: the shared LiveBackend registry is process-global; clear it around every test so a
    cached backend from one test never leaks into the next."""
    from tsfm_playground import occupancy_inference as oi

    oi._LIVE_BACKENDS.clear()
    yield
    oi._LIVE_BACKENDS.clear()


def test_live_backend_shared_instance_and_stream_cache(monkeypatch):
    """P15-M4: get_live_backend returns a PROCESS-SHARED instance, so re-selecting the same
    (decode_mode, combo) is an instant CACHE HIT -- the 2nd live stream re-emits from cache WITHOUT
    re-running the decode (the fake stream_fn yields only ONCE across two identical requests)."""
    import sys

    from tsfm_playground import occupancy_inference as oi

    # (1) shared instance: the same config returns the same object.
    cfg = dict(ckpt_path="/m/best.pt", adapter_module="fake_occ_m4")
    assert oi.get_live_backend(**cfg) is oi.get_live_backend(**cfg)
    # a different config -> a different instance.
    assert oi.get_live_backend(**cfg) is not oi.get_live_backend(
        ckpt_path="/m/other.pt", adapter_module="fake_occ_m4"
    )
    oi._LIVE_BACKENDS.clear()

    # (2) stream cache hit: two identical LIVE streams decode ONCE; the 2nd replays from cache.
    rec: dict = {}
    monkeypatch.setitem(
        sys.modules, "fake_occ_m4",
        _fake_endpoint_streaming_adapter("fake_occ_m4", n_rows=7, rec=rec),
    )

    def _done_p_occupy(resp):
        events = [json.loads(line) for line in resp.text.strip().splitlines() if line.strip()]
        done = [e for e in events if e["event"] == "done"][0]
        return done["response"]["raw"]["occupancy"]["steps_columns"]["p_occupy"]

    with _occupancy_live_client("fake_occ_m4") as client:
        body = {"decode_mode": "door_reset"}
        r1 = client.post("/api/usecases/occupancy_classification/infer/stream", json=body)
        r2 = client.post("/api/usecases/occupancy_classification/infer/stream", json=body)
        assert r1.status_code == 200 and r2.status_code == 200
        for r in (r1, r2):  # both are a full stream ending in `done`
            lines = [ln for ln in r.text.strip().splitlines() if ln.strip()]
            kinds = [json.loads(ln)["event"] for ln in lines]
            assert "step" in kinds and kinds[-1] == "done"
        assert rec["yielded"] == 7  # decoded ONCE: the 2nd request was served from the cache
        assert _done_p_occupy(r1) == _done_p_occupy(r2)  # cache replay is identical
    assert "torch" not in sys.modules


def test_api_occupancy_infer_stream_live_orders_and_reassembles(monkeypatch):
    """LIVE /infer/stream: the bound stream_fn drives a TRUE per-step decode. Assert the wire order
    ready -> step(*N) -> summary -> done, that mode=='live', and that concatenating step.columns
    REASSEMBLES the authoritative done payload's steps_columns. Stays torch-free."""
    import sys

    rec: dict = {}
    monkeypatch.setitem(
        sys.modules, "fake_occ_stream",
        _fake_endpoint_streaming_adapter("fake_occ_stream", n_rows=7, rec=rec),
    )

    with _occupancy_live_client("fake_occ_stream") as client:
        resp = client.post(
            "/api/usecases/occupancy_classification/infer/stream",
            json={"decode_mode": "door_reset"},
        )
        assert resp.status_code == 200
        assert "torch" not in sys.modules  # the committed live seam imports torch only in stream_fn

        events = [json.loads(line) for line in resp.text.strip().splitlines() if line.strip()]
        kinds = [e["event"] for e in events]
        assert "ready" in kinds and "step" in kinds and "summary" in kinds
        assert kinds[-1] == "done"

        # ORDER: ready -> step* -> summary -> done (ignore the leading "stage" + any llm_* events).
        ready_i = kinds.index("ready")
        first_step = kinds.index("step")
        last_step = len(kinds) - 1 - kinds[::-1].index("step")
        summary_i = kinds.index("summary")
        assert ready_i < first_step <= last_step < summary_i < len(kinds) - 1

        done = events[-1]
        assert done["response"]["raw"]["mode"] == "live"  # came through LiveBackend, not replay
        steps_columns = done["response"]["raw"]["occupancy"]["steps_columns"]
        assert len(steps_columns["p_occupy"]) == 7
        assert rec["yielded"] == 7  # the fake stream_fn ran to completion

        steps = [e for e in events if e["event"] == "step"]
        assert steps[0]["i0"] == 0
        assert sum(s["n"] for s in steps) == 7
        streamed_keys = set(steps[0]["columns"].keys())
        assert "p_occupy" in streamed_keys and "pred_state" in streamed_keys
        for key in streamed_keys:
            reassembled: list = []
            for s in steps:
                reassembled.extend(s["columns"][key])
            assert reassembled == steps_columns[key], key

        # summary mirrors the done payload (same builder, both from the assembled frame)
        summary = events[summary_i]
        assert summary["label"] == done["response"]["label"]
        assert summary["text_description"] == done["response"]["text_description"]


def test_occupancy_usecase_stream_live_cancel_stops_early(monkeypatch):
    """CANCELLATION: flipping should_cancel mid-stream (the endpoint flips it on client disconnect)
    makes predict_stream break between steps -> the fake stream_fn yields FEWER than N rows and the
    stream ends with NO ("summary")/("final") (so the endpoint never emits ``done``). Torch-free."""
    import sys

    from tsfm_playground.occupancy_usecase import run_occupancy_usecase_stream
    from tsfm_playground.schemas import OccupancyUsecaseRequest

    rec: dict = {}
    monkeypatch.setitem(
        sys.modules, "fake_occ_stream_cancel",
        _fake_endpoint_streaming_adapter("fake_occ_stream_cancel", n_rows=12, rec=rec),
    )

    cancel = {"flag": False}
    gen = run_occupancy_usecase_stream(
        OccupancyUsecaseRequest(decode_mode="door_reset"),
        should_cancel=lambda: cancel["flag"],
        chunk_size=3,
        ckpt_path="/models/best.pt",
        adapter_module="fake_occ_stream_cancel",
        live_binding={},
    )
    kinds: list = []
    try:
        for kind, _payload in gen:
            kinds.append(kind)
            if kind == "step":  # the client "disconnected" -> cancel after the first streamed chunk
                cancel["flag"] = True
    finally:
        gen.close()  # propagate GeneratorExit down the chain (mirrors the endpoint teardown)

    assert "ready" in kinds and "step" in kinds
    assert "summary" not in kinds and "final" not in kinds  # cancelled -> no terminal -> no `done`
    assert rec["yielded"] < 12  # the decode stopped mid-stream, NOT after all N rows
    assert "torch" not in sys.modules
