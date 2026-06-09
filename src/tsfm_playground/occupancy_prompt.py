"""Prompt construction for LLM explanations of occupancy facts (never calls the LLM).

See docs/occupancy.md for the architecture + extension guide.
"""
from __future__ import annotations

from typing import Any

_SCHEMA_VERSION = "occupancy_llm_prompt.v1"
_COPY_VERBATIM_FIELDS = [
    "status_label",
    "confidence",
    "decode_mode",
    "active_sensor_count",
    "enter_events",
    "leave_events",
    "door_event_count",
    "accuracy",
    "auroc",
]
_DECODE_NOTES = {
    "door_reset": "문 이벤트에서 누적 확률을 리셋하는 배포-정합 디코드",
    "rolling": "리셋 없이 누적하는 온라인 디코드",
    "uniform": "사전확률 없이 센서 신호만 쓰는 디코드",
    "teacher": "GT를 누설하는 참고용 디코드(배포 금지)",
    "trivial": "GT를 누설하는 참고용 디코드(배포 금지)",
}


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
        "decode_mode": decode_mode,
        "decode_mode_note": _DECODE_NOTES.get(decode_mode, ""),
        "active_sensor_count": f"{metrics.get('active_sensor_count', 0)}개",
        "enter_events": f"{enter}회",
        "leave_events": f"{leave}회",
        "door_event_count": f"{metrics.get('door_event_count', 0)}회",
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
        },
        "exact_output_values": exact,
        "copy_verbatim_contract": {
            "source": "facts.exact_output_values",
            "fields": _COPY_VERBATIM_FIELDS,
            "rule": "숫자, 단위, 디코드 이름은 이 필드의 문자열을 그대로 복사한다.",
        },
        "capabilities": [s.get("capability") for s in sensors],
        "active_combo": list(active_combo),
        "decision_boundary": {
            "observed_facts": ["선택된 센서 capability의 활동 수준", "문 이벤트 발생 시점"],
            "model_inference": [f"{decode_mode} 디코드의 p_occupy 곡선과 재실/비재실 판정"],
            "note": "GT 점유(y_state)는 정답 표시용일 뿐 모델 판단 근거가 아니다.",
        },
        "reasoning_guardrails": [
            "p_occupy와 재실/비재실 판정은 모델 출력이며 GT(y_state)를 근거로 쓰지 않는다.",
            "teacher/trivial 디코드는 GT를 누설하는 참고용이며 품질 근거로 쓰지 않는다.",
            "exact_output_values의 숫자/단위 문자열을 재계산하거나 바꾸지 않는다.",
            "payload에 없는 센서명, 시간, 원인을 만들지 않는다.",
        ],
    }
    return {
        "schema_version": _SCHEMA_VERSION,
        "system": (
            "You write concise Korean occupancy explanations for a home occupancy demo. "
            "Use only the facts in the JSON payload. Copy exact_output_values verbatim for "
            "numbers, units, and decode-mode names. The ground-truth occupancy is a label "
            "overlay only, never the model's evidence. Do not invent sensors, times, or causes."
        ),
        "user": {
            "instruction": (
                "재실/비재실 판정 결과를 2~3문장으로 설명하라. "
                "첫 문장은 현재 상태와 재실 확률, 사용한 디코드를 설명하고, "
                "두 번째 문장은 정확도/AUROC와 문 이벤트(귀가/외출) 수를 설명하라. "
                "숫자와 단위는 exact_output_values 문자열을 그대로 복사하라."
            ),
            "facts": facts,
            "output_contract": {
                "language": "ko",
                "tone": "demo_operator_brief",
                "must_copy_exact_values": _COPY_VERBATIM_FIELDS,
                "must_include": ["현재 재실/비재실 상태", "재실 확률", "디코드 이름"],
                "must_not_include": [
                    "마크다운",
                    "JSON",
                    "GT를 근거로 든 표현",
                    "payload에 없는 값",
                ],
            },
        },
    }
