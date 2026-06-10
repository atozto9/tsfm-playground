from __future__ import annotations

from tsfm_playground.config import LlmSettings
from tsfm_playground.llm import (
    GENERATORS,
    LlmLoadError,
    LlmManager,
    LlmResult,
    TransformersTextGenerator,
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
        "현재 상태는 재실이며, 재실 확률은 87.1%입니다. "
        "문 열림 이벤트에서 귀가 24건, 외출 23건이 감지되었습니다. "
        "[참고] Ground truth와 비교했을 때 재실 판단 정확도는 93.4%입니다."
    )
    assert "\n" not in response.text_description
    assert "door_reset" not in response.text_description
    assert "디코드" not in response.text_description
    assert response.raw["llm"]["extra"]["occupancy_validation"]["status"] == "rewritten"


def test_apply_llm_description_keeps_unoccupied_probability_neutral():
    response = apply_llm_description(
        _occupancy_response(status_label="부재", confidence_text="20.0%", label="unoccupied"),
        StaticLlmManager("부재이며, 확률은 20.0%로 높습니다."),
    )

    assert response.text_description.startswith("현재 상태는 부재이며, 재실 확률은 20.0%입니다.")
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


def test_llm_manager_stream_emits_deltas_and_final_result():
    manager = LlmManager(LlmSettings(enabled=True, provider="fake", model_id="fake-qwen"))

    events = list(manager.stream(_power_response().raw["llm_prompt"]))

    assert events[0].status == "delta"
    assert events[-1].status == "generated"
    streamed_text = "".join(event.text or "" for event in events if event.status == "delta")
    assert streamed_text == events[-1].text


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
