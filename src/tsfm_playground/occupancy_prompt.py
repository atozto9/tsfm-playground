"""Prompt construction for LLM explanations of occupancy facts (never calls the LLM).

See docs/occupancy.md for the architecture + extension guide.
"""
from __future__ import annotations

from typing import Any

_SCHEMA_VERSION = "occupancy_llm_prompt.v2"
_COPY_VERBATIM_FIELDS = [
    "status_label",
    "confidence",
    "enter_events",
    "leave_events",
    "accuracy",
]
def build_occupancy_llm_prompt(
    *,
    house_id: str,
    label: str,
    confidence: float,
    decode_mode: str,
    metrics: dict[str, Any],
    events: list[dict[str, Any]],
    sensors: list[dict[str, Any]],
    active_combo: list[int],
) -> dict[str, Any]:
    status_label = "재실" if label == "occupied" else "비재실"
    enter = sum(1 for e in events if e.get("event") == "enter")
    leave = sum(1 for e in events if e.get("event") == "leave")
    auroc = metrics.get("auroc")
    exact = {
        "status_label": status_label,
        "confidence": f"{confidence * 100:.1f}%",
        "active_sensor_count": f"{metrics.get('active_sensor_count', 0)}개",
        "enter_events": f"{enter}건",
        "leave_events": f"{leave}건",
        "door_event_count": f"{metrics.get('door_event_count', 0)}건",
        "accuracy": f"{metrics.get('occupancy_accuracy', 0.0) * 100:.1f}%",
        "auroc": "없음" if auroc is None else f"{auroc:.3f}",
        "house": str(house_id),
    }
    facts = {
        "scenario": "home_occupancy_classification",
        "response_mode": {
            "language": "ko",
            "audience": "demo_operator",
            "format": "plain_text",
            "length": "2~3 sentences",
            "structure": "main_result, door_events, separate_reference_note",
        },
        "exact_output_values": exact,
        "copy_verbatim_contract": {
            "source": "facts.exact_output_values",
            "fields": _COPY_VERBATIM_FIELDS,
            "rule": "숫자와 단위는 이 필드의 문자열을 그대로 복사한다.",
        },
        "capabilities": [s.get("capability") for s in sensors],
        "active_combo": list(active_combo),
        "decision_boundary": {
            "observed_facts": ["선택된 센서 capability의 활동 수준", "문 이벤트 발생 시점"],
            "model_inference": ["p_occupy 곡선과 재실/비재실 판정"],
            "note": "GT 점유(y_state)는 정답 표시용일 뿐 모델 판단 근거가 아니다.",
        },
        "reasoning_guardrails": [
            "p_occupy와 재실/비재실 판정은 모델 출력이며 GT(y_state)를 근거로 쓰지 않는다.",
            "참고용 모드는 GT를 누설할 수 있으므로 품질 근거로 쓰지 않는다.",
            "exact_output_values의 숫자/단위 문자열을 재계산하거나 바꾸지 않는다.",
            "payload에 없는 센서명, 시간, 원인을 만들지 않는다.",
            "내부 decode_mode 이름은 사용자 설명에 쓰지 않는다.",
            "정확도는 [참고] 문장에서만 언급하고 현재 상태 판정 근거처럼 쓰지 않는다.",
        ],
    }
    return {
        "schema_version": _SCHEMA_VERSION,
        "system": (
            "You write concise Korean occupancy explanations for a home occupancy demo. "
            "Use only the facts in the JSON payload. Copy exact_output_values verbatim for "
            "numbers and units. The ground-truth occupancy is a label "
            "overlay only, never the model's evidence. Do not invent sensors, times, or causes."
        ),
        "user": {
            "instruction": (
                "재실/비재실 판정 결과를 짧게 설명하라. "
                "첫 문장은 '현재 상태는 {status_label}이며, "
                "재실 확률은 {confidence}입니다.' 형태로 "
                "현재 상태와 재실 확률을 설명하라. 이어서 문 열림 이벤트 기준 귀가/외출 수를 "
                "설명하라. 마지막에는 반드시 '[참고]'로 시작하는 문장으로 Ground truth와 "
                "비교한 재실 판단 정확도만 별도 참고 정보로 설명하라. 줄바꿈 없이 한 문단으로 "
                "작성하고, 숫자와 단위는 exact_output_values 문자열을 그대로 복사하라."
            ),
            "facts": facts,
            "output_contract": {
                "language": "ko",
                "tone": "demo_operator_brief",
                "must_copy_exact_values": _COPY_VERBATIM_FIELDS,
                "must_include": [
                    "현재 재실/비재실 상태",
                    "재실 확률",
                    "귀가/외출 이벤트 수",
                    "[참고] 정확도",
                ],
                "must_not_include": [
                    "마크다운",
                    "JSON",
                    "AUROC",
                    "decode_mode 이름",
                    "door_reset",
                    "디코드",
                    "GT를 근거로 든 표현",
                    "payload에 없는 값",
                ],
            },
        },
    }
