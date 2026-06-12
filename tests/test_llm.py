from __future__ import annotations

import sys
import types

from tsfm_playground.config import LlmSettings
from tsfm_playground.llm import (
    GENERATORS,
    LlmLoadError,
    LlmManager,
    LlmResult,
    TransformersTextGenerator,
    _normalize_quantization,
    _resolve_torch_device,
    apply_llm_description,
)
from tsfm_playground.schemas import UsecaseResponse


class StaticLlmManager:
    def __init__(self, text: str) -> None:
        self.text = text

    def generate(self, _prompt):
        return LlmResult(
            status="generated",
            provider="transformers",
            model_id="qwen-test",
            text=self.text,
        )


class FailingStreamGenerator:
    provider = "failing"
    source_ref = "failing://test"

    def load(self, _cfg):
        return

    def generate(self, _prompt):
        raise RuntimeError("boom")

    def generate_stream(self, _prompt):
        raise RuntimeError("boom")
        yield ""  # pragma: no cover

    def info_extra(self):
        return {}


class _FakeAvailability:
    def __init__(self, available: bool) -> None:
        self.available = available

    def is_available(self) -> bool:
        return self.available


class _FakeBackends:
    def __init__(self, *, mps: bool) -> None:
        self.mps = _FakeAvailability(mps)


class _FakeTorch:
    def __init__(self, *, cuda: bool = False, mps: bool = False) -> None:
        self.cuda = _FakeAvailability(cuda)
        self.backends = _FakeBackends(mps=mps)


def _power_response() -> UsecaseResponse:
    return UsecaseResponse(
        usecase_id="power_tax_forecast",
        title="Power",
        kind="forecasting",
        status="ok",
        label="ok",
        confidence=1.0,
        text_description="deterministic description",
        raw={"llm_prompt": {"system": "system", "user": {"facts": {}}}},
    )


def _power_response_with_bill() -> UsecaseResponse:
    response = _power_response()
    return response.model_copy(
        update={
            "raw": {
                **response.raw,
                "bill": {"estimated_bill_krw": 24200},
            }
        }
    )


def _power_response_with_bill_and_current_date() -> UsecaseResponse:
    response = _power_response_with_bill()
    return response.model_copy(
        update={
            "raw": {
                **response.raw,
                "llm_prompt": {
                    "user": {
                        "facts": {
                            "exact_output_values": {
                                "billing_current_date": "2026년 6월 5일 현재",
                            }
                        }
                    }
                },
            }
        }
    )


def _occupancy_response(
    *,
    status_label: str = "재실",
    confidence_text: str = "87.1%",
    label: str = "occupied",
) -> UsecaseResponse:
    return UsecaseResponse(
        usecase_id="occupancy_classification",
        title="Occupancy",
        kind="classification",
        status="ok",
        label=label,
        confidence=float(confidence_text.rstrip("%")) / 100.0,
        text_description="deterministic description",
        raw={
            "llm_prompt": {
                "system": "system",
                "user": {
                    "facts": {
                        "exact_output_values": {
                            "status_label": status_label,
                            "confidence": confidence_text,
                            "decode_mode": "door_reset",
                            "enter_events": "24건",
                            "leave_events": "23건",
                            "accuracy": "93.4%",
                        }
                    }
                },
            }
        },
    )


def _temperature_response() -> UsecaseResponse:
    return UsecaseResponse(
        usecase_id="temperature_anomaly",
        title="Temperature",
        kind="anomaly",
        status="warning",
        label="1 anomaly",
        confidence=None,
        text_description="deterministic description",
        raw={
            "llm_prompt": {
                "user": {
                    "facts": {
                        "exact_output_values": {
                            "representative_time": "2026년 04월 19일 11시",
                            "cause_candidate": (
                                "거실 창문 열림 환기 시작 이벤트 이후 실내 온도 하락이 "
                                "이어져 환기 영향이 우선 검토할 원인 후보입니다."
                            ),
                        }
                    }
                }
            }
        },
    )


def test_apply_llm_description_keeps_deterministic_text_for_contract_echo():
    response = apply_llm_description(
        _power_response(),
        StaticLlmManager('{"language": "ko", "must_include": ["현재 누적 전력 사용량"]}'),
    )

    assert response.text_description == "deterministic description"
    assert response.raw["llm"]["status"] == "generated"


def test_apply_llm_description_replaces_text_for_natural_language():
    response = apply_llm_description(
        _power_response(),
        StaticLlmManager("현재 누적 사용량은 120kWh이고 월말 예측은 180kWh입니다."),
    )

    assert response.text_description.startswith("현재 누적 사용량")


def test_apply_llm_description_uses_prompt_for_non_power_usecases():
    response = UsecaseResponse(
        usecase_id="future_llm_usecase",
        title="Future",
        kind="forecasting",
        status="ok",
        label="ok",
        confidence=1.0,
        text_description="deterministic description",
        raw={"llm_prompt": {"system": "system", "user": {"facts": {}}}},
    )

    response = apply_llm_description(
        response,
        StaticLlmManager("LLM generated explanation."),
    )

    assert response.text_description == "LLM generated explanation."
    assert response.raw["llm"]["status"] == "generated"


def test_apply_llm_description_normalizes_occupancy_reference_note():
    response = apply_llm_description(
        _occupancy_response(),
        StaticLlmManager(
            "현재 상태는 재실이며, 재실 확률은 87.1%로 표시되며, "
            "디코드는 door_reset 입니다. 정확도는 93.4%이며, "
            "문 이벤트의 귀가 수 24 회와 외출 수 23 회가 발생합니다."
        ),
    )

    assert response.text_description == (
        "[참고] Ground truth와 비교했을 때 재실 판단 정확도는 93.4%입니다."
    )
    assert "\n" not in response.text_description
    assert "현재 상태는" not in response.text_description
    assert "재실 확률은" not in response.text_description
    assert "문 열림 이벤트" not in response.text_description
    assert "door_reset" not in response.text_description
    assert "디코드" not in response.text_description
    assert response.raw["llm"]["extra"]["occupancy_validation"]["status"] == "rewritten"


def test_apply_llm_description_keeps_unoccupied_probability_neutral():
    response = apply_llm_description(
        _occupancy_response(status_label="부재", confidence_text="20.0%", label="unoccupied"),
        StaticLlmManager("부재이며, 확률은 20.0%로 높습니다."),
    )

    assert response.text_description == (
        "[참고] Ground truth와 비교했을 때 재실 판단 정확도는 93.4%입니다."
    )
    assert "현재 상태는" not in response.text_description
    assert "재실 확률은" not in response.text_description
    assert "높습니다" not in response.text_description
    assert "door_reset" not in response.text_description


def test_apply_llm_description_corrects_hallucinated_expected_bill():
    response = apply_llm_description(
        _power_response_with_bill(),
        StaticLlmManager(
            "월말 총 152.1kWh를 예상했습니다. 월말 예상 요금 152,100 원이 적용됩니다."
        ),
    )

    assert "24,200원" in response.text_description
    assert "152,100" not in response.text_description
    assert response.raw["llm"]["extra"]["validation"]["status"] == "corrected_bill_amount"


def test_apply_llm_description_rejects_untrusted_multi_amount_bill_text():
    response = apply_llm_description(
        _power_response_with_bill(),
        StaticLlmManager("기본요금 1,600원과 전력량요금 32,214원으로 구성됩니다."),
    )

    assert response.text_description == "deterministic description"
    assert response.raw["llm"]["status"] == "fallback"
    assert (
        response.raw["llm"]["extra"]["validation"]["status"]
        == "rejected_missing_expected_bill"
    )


def test_apply_llm_description_corrects_month_only_current_date():
    response = apply_llm_description(
        _power_response_with_bill_and_current_date(),
        StaticLlmManager(
            "2026 년 6 월 현재 누적 사용량은 120kWh이고 예상 전기요금은 24,200원입니다."
        ),
    )

    assert "2026년 6월 5일 현재" in response.text_description
    assert "2026 년 6 월 현재" not in response.text_description
    assert (
        response.raw["llm"]["extra"]["date_validation"]["status"]
        == "corrected_current_date"
    )


def test_apply_llm_description_normalizes_power_usage_kwh_label():
    response = apply_llm_description(
        _power_response_with_bill_and_current_date(),
        StaticLlmManager(
            "2026년 6월 5일 현재 누적 kWh는 120 kWh이며 "
            "월말 예측 kWh는 180 kWh입니다. 예상 전기요금은 24,200원입니다."
        ),
    )

    assert "현재 누적 전력 사용량은 120 kWh" in response.text_description
    assert "월말 예측 전력 사용량은 180 kWh" in response.text_description
    assert "누적 kWh" not in response.text_description
    assert "월말 예측 kWh" not in response.text_description
    assert (
        response.raw["llm"]["extra"]["usage_phrase_validation"]["status"]
        == "normalized_usage_kwh_label"
    )
    assert (
        response.raw["llm"]["extra"]["usage_phrase_original_text"]
        == "2026년 6월 5일 현재 누적 kWh는 120 kWh이며 "
        "월말 예측 kWh는 180 kWh입니다. 예상 전기요금은 24,200원입니다."
    )


def test_apply_llm_description_normalizes_temperature_time_and_cause_phrase():
    response = apply_llm_description(
        _temperature_response(),
        StaticLlmManager(
            "2026-04-19T11:00:00에 19.7 °C가 기준 밖으로 벗어났습니다. "
            "입력 이벤트 '거실 창문 열림 환기 시작 이벤트'와 온도 변화의 시간 관계가 "
            "확인될 수 있으나, 원인 후보는 확정되지 않습니다."
        ),
    )

    assert "2026년 04월 19일 11시" in response.text_description
    assert "2026-04-19T11:00:00" not in response.text_description
    assert (
        "거실 창문 열림 환기 시작 이벤트 이후 실내 온도 하락이 이어져 "
        "환기 영향이 우선 검토할 원인 후보입니다."
    ) in response.text_description
    assert "시간 관계가 확인될 수 있으나" not in response.text_description
    assert (
        response.raw["llm"]["extra"]["temperature_validation"]["status"]
        == "normalized_temperature_text"
    )
    assert response.raw["llm"]["extra"]["temperature_validation"]["fixes"] == [
        "normalized_cause_candidate",
        "normalized_iso_timestamp",
    ]
    assert "temperature_original_text" in response.raw["llm"]["extra"]


def test_fake_llm_uses_temperature_template_for_forecast_band_anomaly():
    manager = LlmManager(LlmSettings(enabled=True, provider="fake", model_id="fake-qwen"))
    result = manager.generate(
        {
            "user": {
                "facts": {
                    "scenario": "temperature_forecast_band_anomaly",
                    "exact_output_values": {
                        "representative_time": "2026년 04월 19일 11시",
                        "observed_temperature": "19.7 °C",
                        "reference_band": "21.4~21.6 °C",
                        "direction": "하락",
                        "anomaly_count": "1개",
                        "anomaly_duration_summary": "1개 구간 (단일 시점)",
                        "detection_basis": "90% TSFM 예측 구간 밖",
                        "temperature_deviation": "1.7 °C 낮음",
                        "primary_context": "입력 이벤트 · 10:55 · 거실 창문 열림",
                        "cause_candidate": (
                            "거실 창문 열림 이후 실내 온도 하락이 이어져 "
                            "환기 영향이 우선 검토할 원인 후보입니다."
                        ),
                    },
                }
            }
        }
    )

    assert result.status == "generated"
    assert "이상온도" in result.text
    assert "2026년 04월 19일 11시" in result.text
    assert "환기 영향이 우선 검토할 원인 후보" in result.text
    assert "kWh" not in result.text


def test_llm_manager_stream_emits_deltas_and_final_result():
    manager = LlmManager(LlmSettings(enabled=True, provider="fake", model_id="fake-qwen"))

    events = list(manager.stream(_power_response().raw["llm_prompt"]))

    assert events[0].status == "delta"
    assert events[-1].status == "generated"
    streamed_text = "".join(event.text or "" for event in events if event.status == "delta")
    assert streamed_text == events[-1].text


def test_prompt_text_includes_output_writing_guidance():
    from tsfm_playground.llm import _prompt_text

    text = _prompt_text(
        {
            "system": "system",
            "user": {
                "instruction": "instruction",
                "facts": {
                    "writing_guidance": {
                        "avoid": ["전보식 요약", "fallback 템플릿 문장 그대로 복사"],
                    },
                },
                "output_contract": {
                    "must_include": ["08:57"],
                    "must_not_include": ["JSON"],
                    "writing_guidance": {
                        "autonomy": "choose natural wording",
                        "avoid_terse_summary": True,
                    },
                },
            },
        }
    )

    assert "Writing guidance:" in text
    assert "choose natural wording" in text
    assert "avoid_terse_summary" in text
    assert "Style bans:" in text
    assert "전보식 요약" in text
    assert "Facts to preserve, not copy verbatim:" in text
    assert "Required points:" not in text


def test_llm_manager_logs_stream_fallback(caplog):
    GENERATORS["failing"] = FailingStreamGenerator
    try:
        manager = LlmManager(
            LlmSettings(enabled=True, provider="failing", model_id="failing-test")
        )

        events = list(manager.stream(_power_response().raw["llm_prompt"]))

        assert events[-1].status == "fallback"
        assert events[-1].error == "boom"
        assert manager.info()["load_error"] == "boom"
        assert "LLM streaming fell back" in caplog.text
    finally:
        GENERATORS.pop("failing", None)


def test_resolve_torch_device_auto_prefers_cuda():
    assert _resolve_torch_device(_FakeTorch(cuda=True, mps=True), "auto") == "cuda"


def test_resolve_torch_device_auto_uses_mps_when_cuda_missing():
    assert _resolve_torch_device(_FakeTorch(cuda=False, mps=True), "auto") == "mps"


def test_resolve_torch_device_auto_leaves_cpu_default_when_accelerators_missing():
    assert _resolve_torch_device(_FakeTorch(), "auto") is None


def test_resolve_torch_device_rejects_unavailable_cuda():
    try:
        _resolve_torch_device(_FakeTorch(cuda=False), "cuda")
    except LlmLoadError as exc:
        assert "CUDA is not available" in str(exc)
    else:
        raise AssertionError("expected unavailable cuda to be rejected")


def test_transformers_llm_rejects_unpinned_remote_trust_code():
    generator = TransformersTextGenerator()

    try:
        generator.load(
            LlmSettings(
                enabled=True,
                provider="transformers",
                model_id="org/custom-model",
                allow_remote_download=True,
                llm_options={"trust_remote_code": True},
            )
        )
    except LlmLoadError as exc:
        assert "commit SHA" in str(exc)
    else:
        raise AssertionError("expected unpinned trust_remote_code to be rejected")


def test_transformers_llm_rejects_unpinned_remote_trust_code_in_model_kwargs():
    generator = TransformersTextGenerator()

    try:
        generator.load(
            LlmSettings(
                enabled=True,
                provider="transformers",
                model_id="org/custom-model",
                allow_remote_download=True,
                llm_options={"model_kwargs": {"trust_remote_code": True}},
            )
        )
    except LlmLoadError as exc:
        assert "commit SHA" in str(exc)
    else:
        raise AssertionError("expected unpinned trust_remote_code to be rejected")


def test_transformers_quantization_option_normalizes_off_and_8bit():
    assert _normalize_quantization(None) is None
    assert _normalize_quantization(False) is None
    assert _normalize_quantization("none") is None
    assert _normalize_quantization("off") is None
    assert _normalize_quantization("8bit") == "8bit"
    assert _normalize_quantization("8-bit") == "8bit"
    assert _normalize_quantization("int8") == "8bit"

    try:
        _normalize_quantization("4bit")
    except LlmLoadError as exc:
        assert "Unsupported llm_options.quantization" in str(exc)
    else:
        raise AssertionError("expected unsupported quantization mode to be rejected")


def test_transformers_8bit_quantization_uses_bnb_config_and_skips_device_move(monkeypatch):
    calls = {}

    class FakeBitsAndBytesConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakeTokenizer:
        @classmethod
        def from_pretrained(cls, source, **kwargs):
            calls["tokenizer"] = {"source": source, "kwargs": kwargs}
            return object()

    class FakeModel:
        device = "cpu"
        hf_device_map = {"": 0}

        def to(self, device):
            calls["to"] = device

    class FakeAutoModelForCausalLM:
        @classmethod
        def from_pretrained(cls, source, **kwargs):
            calls["model"] = {"source": source, "kwargs": kwargs}
            return FakeModel()

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoModelForCausalLM = FakeAutoModelForCausalLM
    fake_transformers.AutoModelForImageTextToText = object
    fake_transformers.AutoProcessor = object
    fake_transformers.AutoTokenizer = FakeTokenizer
    fake_transformers.BitsAndBytesConfig = FakeBitsAndBytesConfig
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    monkeypatch.setitem(sys.modules, "accelerate", types.ModuleType("accelerate"))
    monkeypatch.setitem(sys.modules, "bitsandbytes", types.ModuleType("bitsandbytes"))
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    generator = TransformersTextGenerator()
    generator.load(
        LlmSettings(
            enabled=True,
            provider="transformers",
            model_id="qwen-test",
            device="cuda",
            llm_options={
                "task": "text-generation",
                "torch_dtype": "auto",
                "quantization": "8bit",
            },
        )
    )

    model_kwargs = calls["model"]["kwargs"]
    assert model_kwargs["device_map"] == "auto"
    assert model_kwargs["torch_dtype"] == "auto"
    assert model_kwargs["quantization_config"].kwargs == {"load_in_8bit": True}
    assert "to" not in calls
    assert generator.info_extra()["quantization"] == "8bit"


def test_transformers_generation_kwargs_include_sampling_controls():
    generator = TransformersTextGenerator()
    generator._cfg = LlmSettings(
        enabled=True,
        provider="transformers",
        model_id="qwen-test",
        max_new_tokens=256,
        temperature=0.15,
        top_p=0.85,
        top_k=40,
        repetition_penalty=1.08,
    )

    assert generator._generation_kwargs() == {
        "max_new_tokens": 256,
        "do_sample": True,
        "temperature": 0.15,
        "top_p": 0.85,
        "top_k": 40,
        "repetition_penalty": 1.08,
    }
