from __future__ import annotations

import json
import re

from fastapi.testclient import TestClient

from tsfm_playground.app import create_app
from tsfm_playground.config import BackendSettings, ForecastSettings, LlmSettings, Settings


def test_health(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_index_serves_forecast_workbench(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "tsfm-playground" in resp.text
    assert 'id="forecast-btn"' in resp.text
    assert 'id="result-chart"' in resp.text
    assert 'id="clear-series-btn"' in resp.text
    assert 'id="drop-zone"' in resp.text
    assert 'id="new-series-btn"' in resp.text
    assert 'id="series-editor"' in resp.text
    assert 'id="editor-mode-draw"' in resp.text
    assert 'id="draw-scope-focus"' in resp.text
    assert 'id="draw-focus-panel"' in resp.text
    assert 'id="draw-overview-canvas"' in resp.text
    assert 'id="draw-span-chip"' in resp.text
    assert 'id="draw-span-start-input"' in resp.text
    assert 'id="draw-span-end-input"' in resp.text
    assert 'id="draw-canvas"' in resp.text
    assert 'id="draw-length-input"' in resp.text
    assert 'id="draw-min-input"' in resp.text
    assert 'id="draw-max-input"' in resp.text
    assert 'id="draw-apply-btn"' in resp.text
    assert 'id="series-list-hint"' in resp.text
    assert 'id="input-context-chip"' in resp.text
    assert 'id="validation-msg"' in resp.text
    assert 'id="context-mode-range"' in resp.text
    assert 'id="context-start-input"' in resp.text
    assert 'id="context-end-input"' in resp.text
    assert 'id="context-summary"' in resp.text
    assert 'id="usecase-select"' in resp.text
    assert 'id="load-usecase-demo-btn"' in resp.text
    assert 'id="run-usecase-btn"' in resp.text
    assert 'id="usecase-description"' in resp.text
    assert 'id="cancel-edit-btn"' in resp.text
    assert "forecast_utils.js?v=20260604-temperature-range" in resp.text
    assert "app.js?v=20260604-temperature-range" in resp.text


def test_favicon_is_served(client):
    resp = client.get("/favicon.ico")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("image/svg+xml")


def test_info_reports_fake_backend(client):
    resp = client.get("/api/info")
    assert resp.status_code == 200
    body = resp.json()
    assert body["backend"] == "fake"
    assert body["model_id"] == "default"
    assert body["loaded"] is True
    assert body["defaults"]["horizon"] == 6
    assert body["defaults"]["initial_demo"] == "power_real"
    assert body["capabilities"]["quantiles"] is True


def test_app_js_embeds_recent_kepco_power_demo(client):
    resp = client.get("/app.js")
    assert resp.status_code == 200
    assert "daily_kwh_kepco_personal_202604" in resp.text
    assert "2025-01-01,6.99" in resp.text
    assert "2025-12-31,9.66" in resp.text
    assert "2026-03-15,5.66" in resp.text
    assert "2026-04-24,2.78" in resp.text
    assert "12.75" in resp.text
    assert "power_real" in resp.text
    assert "progressiveTierTooltip" in resp.text
    assert 'metric.label === "누진 구간"' in resp.text


def test_app_js_embeds_synthetic_temperature_demo(client):
    resp = client.get("/app.js")
    assert resp.status_code == 200
    assert "solo-w1w2-2026-04-19_11-00-00-tempanom" in resp.text
    assert "synth_csv2_2026-04-13__2026-04-19.json" in resp.text
    assert "window_open" in resp.text
    assert "temperature_living" in resp.text
    assert "2026-04-15T21:40:00" in resp.text
    assert "2026-04-19T13:30:00" in resp.text
    assert "contextMode: \"range\"" in resp.text
    assert "TEMPERATURE_DEMO_CONTEXT_LENGTH = 512" in resp.text
    assert "contextEnd: SYNTHETIC_TEMPERATURE_DEMO.contextLength" in resp.text
    assert "quantiles: [0.01, 0.5, 0.99]" in resp.text
    assert "actual_window" in resp.text
    assert "forecast_quantile_band" in resp.text
    assert "activateUsecase(event.target.value, { loadDemo: true })" in resp.text
    assert "activateUsecase(usecase.id, { loadDemo: true })" in resp.text
    assert "Canonical authored reasoning text is not used" in resp.text


def test_models_reports_active_default(client):
    resp = client.get("/api/models")
    assert resp.status_code == 200
    body = resp.json()
    assert body["models"] == [
        {
            "id": "default",
            "label": "fake",
            "backend": "fake",
            "active": True,
            "loaded": True,
            "source_ref": "fake://linear-trend",
        }
    ]


def test_forecast_runs_against_fake_backend(client):
    payload = {
        "series": [{"id": "a", "name": "A", "values": [1, 2, 4, 7]}],
        "horizon": 3,
        "quantiles": [0.1, 0.5, 0.9],
        "target": "value",
    }
    resp = client.post("/api/forecast", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["backend"] == "fake"
    assert body["model_id"] == "default"
    assert body["input_echo"][0]["stats"]["length"] == 4
    assert body["forecasts"][0]["id"] == "a"
    assert len(body["forecasts"][0]["point"]) == 3
    assert set(body["forecasts"][0]["quantiles"]) == {"0.1", "0.5", "0.9"}
    assert body["context"] == {
        "mode": "full",
        "start_index": None,
        "end_index": None,
        "original_lengths": {},
    }


def test_forecast_echoes_range_context(client):
    payload = {
        "series": [{"id": "a", "name": "A", "values": [2, 4, 7]}],
        "horizon": 2,
        "quantiles": [0.5],
        "target": "value",
        "context": {
            "mode": "range",
            "start_index": 1,
            "end_index": 4,
            "original_lengths": {"a": 4},
        },
    }
    resp = client.post("/api/forecast", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["context"]["mode"] == "range"
    assert body["context"]["start_index"] == 1
    assert body["context"]["end_index"] == 4
    assert body["context"]["original_lengths"] == {"a": 4}
    assert body["input_echo"][0]["values"] == [2.0, 4.0, 7.0]


def test_forecast_rejects_inconsistent_range_context(client):
    payload = {
        "series": [{"id": "a", "values": [2, 4]}],
        "horizon": 2,
        "quantiles": [0.5],
        "context": {
            "mode": "range",
            "start_index": 1,
            "end_index": 4,
            "original_lengths": {"a": 4},
        },
    }
    resp = client.post("/api/forecast", json=payload)
    assert resp.status_code == 422
    assert "range context length" in resp.text


def test_forecast_validates_future_covariate_length(client):
    payload = {
        "series": [{"id": "a", "values": [1, 2, 3]}],
        "horizon": 3,
        "quantiles": [0.5],
        "covariates": [{"name": "promo", "values": [1, 0], "alignment": "future"}],
    }
    resp = client.post("/api/forecast", json=payload)
    assert resp.status_code == 422
    assert re.search("future covariate", resp.text)


def test_forecast_respects_max_horizon(client):
    payload = {
        "series": [{"id": "a", "values": [1, 2, 3]}],
        "horizon": 7,
        "quantiles": [0.5],
    }
    resp = client.post("/api/forecast", json=payload)
    assert resp.status_code == 422
    assert "max_horizon" in resp.text


def test_usecases_lists_demo_scenarios(client):
    resp = client.get("/api/usecases")
    assert resp.status_code == 200
    body = resp.json()
    assert [item["id"] for item in body["usecases"]] == [
        "occupancy_classification",
        "power_tax_forecast",
        "temperature_anomaly",
    ]
    assert [item["kind"] for item in body["usecases"]] == [
        "classification",
        "forecasting",
        "anomaly",
    ]
    capabilities = {item["id"]: item for item in body["usecases"]}
    assert capabilities["occupancy_classification"]["requires_forecast"] is False
    assert capabilities["occupancy_classification"]["llm_description"] is False
    assert capabilities["power_tax_forecast"]["requires_forecast"] is True
    assert capabilities["power_tax_forecast"]["llm_description"] is True
    assert capabilities["temperature_anomaly"]["requires_forecast"] is True
    assert capabilities["temperature_anomaly"]["llm_description"] is False


def test_occupancy_usecase_returns_classification_description(client):
    payload = {
        "series": [
            {"id": "load", "name": "plug_load_kw", "values": [0.5, 0.6, 2.2, 3.0, 3.4]},
            {"id": "co2", "name": "co2_ppm", "values": [440, 460, 620, 760, 810]},
            {"id": "wifi", "name": "wifi_clients", "values": [1, 2, 9, 13, 16]},
        ],
        "horizon": 2,
        "quantiles": [0.5],
    }
    resp = client.post("/api/usecases/occupancy_classification/run", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["kind"] == "classification"
    assert body["label"] == "occupied"
    assert "설명" in body["text_description"] or "분류" in body["text_description"]
    assert body["forecast"] is None


def test_power_tax_usecase_runs_forecast_and_description(client):
    payload = {
        "series": [
            {
                "id": "power",
                "name": "daily_kwh",
                "values": [8.0, 9.0, 10.0, 11.0, 12.0],
            }
        ],
        "horizon": 2,
        "quantiles": [0.5],
        "model_options": {
            "tariff": {
                "voltage": "low",
                "year": 2026,
                "month": 6,
                "current_day": 5,
                "days_in_month": 7,
                "climate_rate_krw_per_kwh": 9,
                "fuel_adjustment_rate_krw_per_kwh": 5,
            }
        },
    }
    resp = client.post("/api/usecases/power_tax_forecast/run", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["kind"] == "forecasting"
    assert body["forecast"]["backend"] == "fake"
    assert len(body["forecast"]["forecasts"][0]["point"]) == 2
    metric_labels = [metric["label"] for metric in body["metrics"]]
    assert "월말 예측 사용량" in metric_labels
    assert "예측 구간 사용량" not in metric_labels
    assert body["raw"]["usage"]["forecast_window_kwh"] == 27
    assert body["raw"]["usage"]["projected_month_kwh"] == 77
    assert body["raw"]["bill"]["active_tier"] == "1단계"
    assert body["raw"]["bill"]["power_industry_fund_krw"] == 300
    assert body["raw"]["bill"]["rates"]["power_industry_fund_rate"] == 0.027
    assert body["raw"]["bill"]["estimated_bill_krw"] == 12650
    assert body["raw"]["bill"]["tier_schedule"][0]["tier"] == "1단계"
    assert body["raw"]["bill"]["tier_schedule"][1]["tier"] == "2단계"
    assert body["raw"]["bill"]["tier_schedule"][2]["tier"] == "3단계"
    prompt = body["raw"]["llm_prompt"]
    assert prompt["schema_version"] == "power_tax_llm_prompt.v2"
    facts = prompt["user"]["facts"]
    assert facts["exact_output_values"]["estimated_bill"] == "12,650 원"
    assert facts["monthly_usage_kwh"]["current_cumulative"] == 50.0
    assert facts["monthly_usage_kwh"]["forecast_added_until_month_end"] == 27.0
    assert facts["monthly_usage_kwh"]["projected_month_total"] == 77.0
    assert facts["progressive_tariff"]["active_tier"] == "1단계"
    assert facts["estimated_bill_krw"]["total"] == 12650
    component_labels = [
        component["label"] for component in facts["estimated_bill_krw"]["components"]
    ]
    assert component_labels == [
        "기본요금",
        "전력량요금",
        "기후환경요금",
        "연료비조정요금",
        "부가가치세",
        "전력산업기반기금",
    ]
    prompt_json = json.dumps(prompt, ensure_ascii=False)
    assert "forecast_window_kwh" not in prompt_json
    assert "화석료" not in prompt_json
    assert "에너지료" not in prompt_json
    assert "전력산업금" not in prompt_json


def test_power_tax_usecase_bills_only_latest_month_window(client):
    payload = {
        "series": [
            {
                "id": "power",
                "name": "daily_kwh",
                "values": [
                    100.0,
                    100.0,
                    100.0,
                    8.0,
                    9.0,
                    10.0,
                    11.0,
                    12.0,
                    13.0,
                    14.0,
                    15.0,
                    16.0,
                    17.0,
                ],
            }
        ],
        "horizon": 2,
        "quantiles": [0.5],
        "model_options": {
            "tariff": {
                "voltage": "low",
                "year": 2026,
                "month": 6,
                "current_day": 5,
                "days_in_month": 7,
                "climate_rate_krw_per_kwh": 9,
                "fuel_adjustment_rate_krw_per_kwh": 5,
            }
        },
    }
    resp = client.post("/api/usecases/power_tax_forecast/run", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["raw"]["billing_window"]["source_series_length"] == 13
    assert body["raw"]["billing_window"]["start_index"] == 8
    assert body["raw"]["billing_window"]["observed_days"] == 5
    assert body["raw"]["usage"]["observed_kwh"] == 75
    assert body["raw"]["usage"]["projected_month_kwh"] == 112
    facts = body["raw"]["llm_prompt"]["user"]["facts"]
    assert facts["billing_month"]["observed_days"] == 5
    assert facts["monthly_usage_kwh"]["current_cumulative"] == 75.0
    assert facts["monthly_usage_kwh"]["projected_month_total"] == 112.0
    assert "start_index" not in json.dumps(facts, ensure_ascii=False)


def test_power_tax_usecase_clamps_days_in_month_to_calendar_month(client):
    payload = {
        "series": [{"id": "power", "name": "daily_kwh", "values": [1.0] * 24}],
        "horizon": 2,
        "quantiles": [0.5],
        "model_options": {
            "tariff": {
                "year": 2026,
                "month": 4,
                "current_day": 24,
                "days_in_month": 31,
            }
        },
    }

    resp = client.post("/api/usecases/power_tax_forecast/run", json=payload)

    assert resp.status_code == 200
    body = resp.json()
    assert body["raw"]["period"]["days_in_month"] == 30
    assert body["raw"]["usage"]["remaining_days"] == 6


def test_power_tax_usecase_can_replace_description_with_configured_llm():
    settings = Settings(
        backend=BackendSettings(name="fake"),
        forecast=ForecastSettings(horizon=6, quantiles=[0.1, 0.5, 0.9], max_horizon=6),
        llm=LlmSettings(enabled=True, provider="fake", model_id="fake-qwen"),
    )
    app = create_app(settings)
    payload = {
        "series": [
            {
                "id": "power",
                "name": "daily_kwh",
                "values": [8.0, 9.0, 10.0, 11.0, 12.0],
            }
        ],
        "horizon": 2,
        "quantiles": [0.5],
        "model_options": {
            "tariff": {
                "voltage": "low",
                "year": 2026,
                "month": 6,
                "current_day": 5,
                "days_in_month": 7,
            }
        },
    }

    with TestClient(app) as test_client:
        resp = test_client.post("/api/usecases/power_tax_forecast/run", json=payload)

    assert resp.status_code == 200
    body = resp.json()
    assert "월말 예측 사용량" in body["text_description"]
    assert body["raw"]["llm"]["status"] == "generated"
    assert body["raw"]["llm"]["provider"] == "fake"
    assert body["raw"]["llm"]["model_id"] == "fake-qwen"


def test_power_tax_usecase_streams_llm_description():
    settings = Settings(
        backend=BackendSettings(name="fake"),
        forecast=ForecastSettings(horizon=6, quantiles=[0.1, 0.5, 0.9], max_horizon=6),
        llm=LlmSettings(enabled=True, provider="fake", model_id="fake-qwen"),
    )
    app = create_app(settings)
    payload = {
        "series": [
            {
                "id": "power",
                "name": "daily_kwh",
                "values": [8.0, 9.0, 10.0, 11.0, 12.0],
            }
        ],
        "horizon": 2,
        "quantiles": [0.5],
        "model_options": {
            "tariff": {
                "voltage": "low",
                "year": 2026,
                "month": 6,
                "current_day": 5,
                "days_in_month": 7,
            }
        },
    }

    with TestClient(app) as test_client:
        resp = test_client.post("/api/usecases/power_tax_forecast/run/stream", json=payload)

    assert resp.status_code == 200
    events = [json.loads(line) for line in resp.text.splitlines() if line.strip()]
    event_names = [event["event"] for event in events]
    assert event_names[0] == "stage"
    assert "forecast" in event_names
    assert "usecase" in event_names
    assert "llm_start" in event_names
    assert "llm_delta" in event_names
    assert event_names[-1] == "done"
    done = events[-1]["response"]
    assert done["raw"]["llm"]["status"] == "generated"
    assert "월말 예측 사용량" in done["text_description"]


def test_temperature_usecase_reports_anomaly_event(client):
    payload = {
        "series": [
            {
                "id": "temp",
                "name": "ambient_temperature",
                "values": [22.0, 22.2, 21.9, 22.1, 35.0, 22.0, 21.8],
            }
        ],
        "horizon": 2,
        "quantiles": [0.5],
    }
    resp = client.post("/api/usecases/temperature_anomaly/run", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["kind"] == "anomaly"
    assert body["status"] in {"warning", "critical"}
    assert body["events"][0]["index"] == 4


def test_temperature_usecase_compares_range_holdout_to_forecast_band(client):
    full_timestamps = [
        "2026-04-12T09:40:00",
        "2026-04-12T09:50:00",
        "2026-04-12T10:00:00",
        "2026-04-12T10:10:00",
        "2026-04-12T10:20:00",
        "2026-04-12T10:30:00",
        "2026-04-12T10:40:00",
        "2026-04-12T10:50:00",
        "2026-04-12T11:00:00",
        "2026-04-12T11:10:00",
        "2026-04-12T11:20:00",
    ]
    payload = {
        "series": [
            {
                "id": "living",
                "name": "temperature_living",
                "values": [21.5, 21.5, 21.5, 21.5, 21.5],
                "timestamps": full_timestamps[:5],
            },
            {
                "id": "bed1",
                "name": "temperature_bed1",
                "values": [21.4, 21.4, 21.4, 21.4, 21.4],
                "timestamps": full_timestamps[:5],
            },
        ],
        "horizon": 6,
        "quantiles": [0.01, 0.5, 0.99],
        "context": {
            "mode": "range",
            "start_index": 0,
            "end_index": 5,
            "original_lengths": {"living": 11, "bed1": 11},
        },
        "model_options": {
            "temperature_context": {
                "source": {
                    "dataset": "synthetic_corpus",
                    "sample_id": "solo-w1w2-2026-04-12_10-39-00-tempanom",
                },
                "scenario_tag": "ventilation",
                "observed": {
                    "timestamp": "2026-04-12T10:40:00",
                    "value": 19.7,
                    "direction": "drop",
                    "anomaly_score": 1.0,
                },
                "comparison": {"temperature_bed1_at_anchor": 21.4},
                "actual_window": {
                    "series_id": "living",
                    "series_name": "temperature_living",
                    "start_index": 5,
                    "values": [19.7, 19.7, 19.7, 20.9, 21.5, 21.5],
                    "timestamps": full_timestamps[5:],
                },
                "events": [
                    {
                        "type": "window_open",
                        "label": "거실 창문 열림",
                        "timestamp": "2026-04-12T10:30:00",
                        "relation": "leading",
                    },
                    {
                        "type": "window_closed",
                        "label": "거실 창문 닫힘",
                        "timestamp": "2026-04-12T10:55:00",
                        "relation": "lagging",
                    },
                ],
            }
        },
    }

    resp = client.post("/api/usecases/temperature_anomaly/run", json=payload)

    assert resp.status_code == 200
    body = resp.json()
    assert body["forecast"]["backend"] == "fake"
    assert body["raw"]["detector"] == "forecast-quantile-band"
    assert body["status"] == "critical"
    assert body["label"] == "3 anomaly"
    assert "q0.01~q0.99 band" in body["text_description"]
    assert "10:30~11:20 실측" in body["text_description"]
    assert "거실 창문" in body["text_description"]
    metric_labels = [metric["label"] for metric in body["metrics"]]
    assert metric_labels[:2] == ["원인 컨텍스트", "TSFM score"]
    assert "판정 기준" in metric_labels
    assert "비교 구간" in metric_labels
    assert "예측 범위" in metric_labels
    anomaly_events = [event for event in body["events"] if event["label"] == "temperature_outlier"]
    assert [event["index"] for event in anomaly_events] == [5, 6, 7]
    assert "forecast band q0.01~q0.99" in anomaly_events[0]["description"]
    context_events = [
        event for event in body["events"] if event["label"] in {"window_open", "window_closed"}
    ]
    assert [event["index"] for event in context_events] == [5, 7]
    raw = body["raw"]["forecast_anomaly"]
    assert raw["band"] == {"low_key": "0.01", "high_key": "0.99"}
    assert raw["coverage"] == {
        "matched_points": 6,
        "actual_points": 6,
        "forecast_points": 6,
        "low_quantile_points": 6,
        "high_quantile_points": 6,
        "length_mismatch": False,
    }
    assert raw["actual_window"]["start_index"] == 5
    assert raw["comparisons"][0]["direction"] == "drop"
    assert raw["comparisons"][-1]["direction"] == "normal"


def test_temperature_usecase_uses_synthetic_context(client):
    payload = {
        "series": [
            {
                "id": "living",
                "name": "temperature_living",
                "values": [21.5, 21.5, 21.5, 21.5, 21.5, 19.7, 19.7, 19.7, 20.9],
                "timestamps": [
                    "2026-04-12T09:40:00",
                    "2026-04-12T09:50:00",
                    "2026-04-12T10:00:00",
                    "2026-04-12T10:10:00",
                    "2026-04-12T10:20:00",
                    "2026-04-12T10:30:00",
                    "2026-04-12T10:40:00",
                    "2026-04-12T10:50:00",
                    "2026-04-12T11:00:00",
                ],
            },
            {
                "id": "bed1",
                "name": "temperature_bed1",
                "values": [21.4] * 9,
                "timestamps": [
                    "2026-04-12T09:40:00",
                    "2026-04-12T09:50:00",
                    "2026-04-12T10:00:00",
                    "2026-04-12T10:10:00",
                    "2026-04-12T10:20:00",
                    "2026-04-12T10:30:00",
                    "2026-04-12T10:40:00",
                    "2026-04-12T10:50:00",
                    "2026-04-12T11:00:00",
                ],
            },
        ],
        "horizon": 2,
        "quantiles": [0.5],
        "model_options": {
            "temperature_context": {
                "source": {
                    "dataset": "synthetic_corpus",
                    "sample_id": "solo-w1w2-2026-04-12_10-39-00-tempanom",
                },
                "observed": {
                    "timestamp": "2026-04-12T10:40:00",
                    "value": 19.7,
                    "anomaly_score": 1.0,
                },
                "expected_range": {"low": 21.41, "median": 21.465, "high": 21.57},
                "comparison": {"temperature_bed1_at_anchor": 21.4},
                "events": [
                    {
                        "type": "window_open",
                        "label": "거실 창문 열림",
                        "timestamp": "2026-04-12T10:30:00",
                        "relation": "leading",
                    },
                    {
                        "type": "window_closed",
                        "label": "거실 창문 닫힘",
                        "timestamp": "2026-04-12T10:55:00",
                        "relation": "lagging",
                    },
                ],
            }
        },
    }

    resp = client.post("/api/usecases/temperature_anomaly/run", json=payload)

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "critical"
    assert body["confidence"] == 0.99
    assert "거실 창문" in body["text_description"]
    assert "예측 범위 21.4~21.6°C" in body["text_description"]
    assert "침실 온도는 21.4°C" in body["text_description"]
    assert body["label"] == "1 anomaly"
    labels = [event["label"] for event in body["events"]]
    assert labels == ["window_open", "window_closed", "temperature_outlier"]
    anomaly_events = [event for event in body["events"] if event["label"] == "temperature_outlier"]
    assert len(anomaly_events) == 1
    assert anomaly_events[0]["index"] == 6
    assert anomaly_events[0]["value"] == 19.7
    assert "2026-04-12T10:40:00" in anomaly_events[0]["description"]
    metric_labels = [metric["label"] for metric in body["metrics"]]
    assert "관측 온도" in metric_labels
    assert "예측 범위" in metric_labels
    event_metric = next(metric for metric in body["metrics"] if metric["label"] == "탐지 이벤트")
    assert event_metric["value"] == "1"
    assert body["raw"]["temperature_context"]["source"]["dataset"] == "synthetic_corpus"


def test_temperature_context_describes_rise_without_ventilation(client):
    payload = {
        "series": [
            {
                "id": "probe",
                "name": "temperature_probe",
                "values": [21.0, 21.1, 20.9, 23.4, 21.0],
                "timestamps": [
                    "2026-04-13T10:00:00",
                    "2026-04-13T10:10:00",
                    "2026-04-13T10:20:00",
                    "2026-04-13T10:30:00",
                    "2026-04-13T10:40:00",
                ],
            }
        ],
        "horizon": 2,
        "quantiles": [0.5],
        "model_options": {
            "temperature_context": {
                "source": {"dataset": "synthetic_corpus", "sample_id": "rise-demo"},
                "observed": {
                    "timestamp": "2026-04-13T10:30:00",
                    "value": 23.4,
                    "direction": "rise",
                    "anomaly_score": 0.92,
                },
                "expected_range": {"low": 20.9, "median": 21.0, "high": 21.2},
                "comparison": {"temperature_bed1_at_anchor": 21.0},
                "events": [
                    {
                        "type": "hvac_boost",
                        "label": "난방 출력 상승",
                        "timestamp": "2026-04-13T10:25:00",
                        "relation": "leading",
                    }
                ],
            }
        },
    }

    resp = client.post("/api/usecases/temperature_anomaly/run", json=payload)

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "critical"
    assert body["label"] == "1 anomaly"
    assert "23.4°C까지 올라가" in body["text_description"]
    assert "환기" not in body["text_description"]
    assert "외기" not in body["text_description"]
    anomaly_events = [event for event in body["events"] if event["label"] == "temperature_outlier"]
    assert len(anomaly_events) == 1
    assert anomaly_events[0]["index"] == 3
    assert "상승 이상온도" in anomaly_events[0]["description"]


def test_temperature_context_falls_back_to_observed_value_without_timestamps(client):
    payload = {
        "series": [
            {
                "id": "temp",
                "name": "ambient_temperature",
                "values": [21.0, 21.1, 19.4, 21.0],
            }
        ],
        "horizon": 2,
        "quantiles": [0.5],
        "model_options": {
            "temperature_context": {
                "observed": {
                    "timestamp": "2026-04-14T08:30:00",
                    "value": 19.4,
                    "direction": "drop",
                    "anomaly_score": 0.94,
                },
                "expected_range": {"low": 20.8, "median": 21.0, "high": 21.2},
            }
        },
    }

    resp = client.post("/api/usecases/temperature_anomaly/run", json=payload)

    assert resp.status_code == 200
    body = resp.json()
    assert body["label"] == "1 anomaly"
    anomaly_events = [event for event in body["events"] if event["label"] == "temperature_outlier"]
    assert len(anomaly_events) == 1
    assert anomaly_events[0]["index"] == 2
    assert anomaly_events[0]["value"] == 19.4


def test_parse_file_csv(client):
    resp = client.post(
        "/api/parse-file",
        files={"file": ("sample.csv", b"date,y\n2026-01-01,1\n2026-01-02,2\n")},
    )
    assert resp.status_code == 200
    assert resp.json()["series"] == [{"name": "y", "values": [1.0, 2.0], "timestamps": None}]
