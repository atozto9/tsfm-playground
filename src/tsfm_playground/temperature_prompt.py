"""Prompt construction for LLM explanations of temperature anomaly facts."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from .schemas import UsecaseEvent

_SCHEMA_VERSION = "temperature_anomaly_llm_prompt.v11"
_COPY_VERBATIM_FIELDS = [
    "representative_time",
    "observed_temperature",
    "reference_band",
    "direction",
    "temperature_deviation",
    "anomaly_count",
    "anomaly_duration_summary",
    "segment_summary",
    "segment_evidence_summary",
    "detection_basis",
    "primary_context",
    "cause_candidate",
]
_OPTIONAL_COPY_VERBATIM_FIELDS = [
    "occupancy_state",
    "occupancy_attention",
    "safety_escalation",
]
_MUST_NOT_INCLUDE = [
    "마크다운",
    "JSON",
    "확정 원인",
    "payload에 없는 센서명",
    "payload에 없는 온도값이나 시간",
    "이탈 배율",
    "band 이탈",
    "breach_score",
    "ISO 8601 timestamp",
    "T가 들어간 timestamp",
    "backend",
    "model_id",
    "prep_time_s",
    "forecast_time_s",
    "records",
    "field name",
]
_CONTEXT_EVENT_ADJACENCY = timedelta(minutes=30)
_CONTEXT_EVENT_INDEX_MARGIN = 3
_SAFETY_CONTEXT_TERMS = (
    "화재",
    "연기",
    "탄내",
    "그을음",
    "과열",
    "불꽃",
    "fire",
    "smoke",
    "burn",
    "overheat",
)


def _assessment_uses_forecast(assessment: dict[str, Any] | None) -> bool:
    return bool(
        assessment
        and assessment.get("method") == "rolling_forecast_quantile_band"
    )


def _assessment_basis_label(assessment: dict[str, Any] | None) -> str:
    if not assessment:
        return "context 기준 범위"
    band = assessment.get("band") if isinstance(assessment.get("band"), dict) else {}
    raw = assessment.get("band_basis_label") or band.get("basis_label")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return "TSFM 예측 구간" if _assessment_uses_forecast(assessment) else "정상 context 구간"


def _context_events_contain_safety_signal(context_events: list[dict[str, Any]]) -> bool:
    for event in context_events:
        text = " ".join(str(value or "") for value in event.values()).lower()
        if any(term in text for term in _SAFETY_CONTEXT_TERMS):
            return True
    return False


def _temperature_safety_escalation_policy(
    *,
    status: str,
    representative: dict[str, Any] | None,
    context_events: list[dict[str, Any]],
) -> dict[str, Any]:
    direction = (
        _direction_label(str(representative.get("direction") or ""))
        if representative
        else ""
    )
    has_safety_signal = _context_events_contain_safety_signal(context_events)
    if has_safety_signal:
        return {
            "level": "immediate_safety_escalation",
            "priority": "즉시 알림 및 현장 확인 우선",
            "operator_language": (
                "화재, 연기, 과열 등 안전 관련 입력 단서가 있으면 재실 여부와 무관하게 "
                "즉시 알림과 현장 확인을 우선한다."
            ),
            "fire_language_rule": (
                "화재는 확정하지 말고 '화재 가능성을 배제할 수 없음' 또는 "
                "'안전 위험 가능성'으로만 표현한다."
            ),
            "occupancy_override": (
                "재실 가능성이 높아도 사용자 방해 최소화보다 안전 알림을 우선한다."
            ),
        }
    if status == "critical" and direction == "상승":
        return {
            "level": "safety_watch",
            "priority": "즉시 확인 우선",
            "operator_language": (
                "상승 방향의 위험 구간은 과열 등 안전 위험 가능성을 배제하지 않고 "
                "즉시 확인 대상으로 설명한다."
            ),
            "fire_language_rule": (
                "TSFM 이탈만으로 화재를 언급하지 않는다. 명시적 화재/연기/과열 단서나 "
                "실내 온도로 보기 어려운 극단적 고온이 있을 때만 가능성으로 언급한다."
            ),
            "occupancy_override": (
                "재실 가능성이 높아도 안전 확인이 필요하면 즉시 알림/현장 확인을 우선한다."
            ),
        }
    if status == "critical":
        return {
            "level": "urgent_check",
            "priority": "즉시 확인",
            "operator_language": (
                "위험 수준 구간은 원인을 확정하지 않되 즉시 확인 대상으로 설명한다."
            ),
            "fire_language_rule": "화재나 고장으로 단정하지 않는다.",
            "occupancy_override": (
                "재실 가능성이 높은 경우에도 불편 확인과 안전 확인을 함께 고려한다."
            ),
        }
    return {
        "level": "routine",
        "priority": "일반 확인",
        "operator_language": (
            "명시적 안전 단서가 없으면 사용자 방해를 줄이며 체감 불편과 주변 조건을 확인한다."
        ),
        "fire_language_rule": "화재 가능성은 언급하지 않는다.",
        "occupancy_override": "없음",
    }


def _safety_escalation_text(policy: dict[str, Any]) -> str:
    level = str(policy.get("level") or "routine")
    if level == "immediate_safety_escalation":
        return (
            "안전 관련 입력 단서가 있어 화재 가능성을 배제하지 않고 "
            "즉시 알림과 현장 확인을 우선합니다."
        )
    if level == "safety_watch":
        return (
            "상승 방향의 위험 구간이므로 과열 등 안전 위험 가능성을 배제하지 않고 "
            "즉시 확인 대상으로 다룹니다."
        )
    if level == "urgent_check":
        return "위험 수준 구간이므로 원인을 단정하지 않고 즉시 확인 대상으로 다룹니다."
    return "없음"


def build_temperature_llm_prompt(
    *,
    series_name: str,
    status: str,
    label: str,
    detector: str,
    context: dict[str, Any],
    anomaly_assessment: dict[str, Any] | None,
    events: list[UsecaseEvent],
    anomaly_point_count: int | None = None,
) -> dict[str, Any]:
    anomaly_events = [event for event in events if event.label == "temperature_outlier"]
    point_count = _anomaly_point_count(anomaly_assessment, anomaly_events, anomaly_point_count)
    basis_label = _assessment_basis_label(anomaly_assessment)
    scenario = (
        "temperature_forecast_band_anomaly"
        if _assessment_uses_forecast(anomaly_assessment)
        else "temperature_sliding_context_anomaly"
    )
    representative = _representative_anomaly(anomaly_assessment, context, anomaly_events)
    anomaly_segments = _compact_anomaly_segments(anomaly_assessment, anomaly_events)
    context_events = _compact_context_events(
        context,
        anomaly_assessment=anomaly_assessment,
        anomaly_events=anomaly_events,
        representative=representative,
    )
    occupancy_context = _compact_occupancy_context(context)
    safety_policy = _temperature_safety_escalation_policy(
        status=status,
        representative=representative,
        context_events=context_events,
    )
    cause_candidates = _cause_candidates(context_events, representative)
    detection = {
        "status": status,
        "label": label,
        "detector": detector,
        **_inference_detection_fields(anomaly_assessment, context),
    }
    comparison_window = _comparison_window(context, anomaly_assessment)
    exact_values = _exact_output_values(
        status=status,
        label=label,
        representative=representative,
        anomaly_count=len(anomaly_events),
        anomaly_point_count=point_count,
        anomaly_segments=anomaly_segments,
        context_events=context_events,
        detection=detection,
        comparison_window=comparison_window,
        cause_candidates=cause_candidates,
        occupancy_context=occupancy_context,
        safety_policy=safety_policy,
    )
    copy_fields = _copy_verbatim_fields(exact_values)
    narrative_plan = _narrative_plan(
        exact_values=exact_values,
        basis_label=basis_label,
        context_events=context_events,
        cause_candidates=cause_candidates,
        occupancy_context=occupancy_context,
        safety_policy=safety_policy,
    )
    must_include = [
        "대표 이상 시점",
        "관측 온도",
        basis_label,
        "이탈 방향",
        "primary_context 또는 주요 context 이벤트",
        "원인 후보는 단정이 아니라 후보라는 표현",
    ]
    if occupancy_context:
        must_include.append("재실/부재에 따른 사용자 주의 맥락")
    if safety_policy["level"] != "routine":
        must_include.append("안전 위험 가능성과 알림 우선순위")
    facts = {
        "scenario": scenario,
        "response_mode": {
            "language": "ko",
            "audience": "demo_operator",
            "format": "plain_text",
            "length": "2~3 sentences",
        },
        "exact_output_values": exact_values,
        "copy_verbatim_contract": {
            "source": "facts.exact_output_values",
            "fields": copy_fields,
            "rule": (
                "숫자, 단위, 시간, 원인 후보 문구, 재실/부재 주의 문구, 안전 알림 문구는 "
                "이 필드의 문자열을 그대로 복사한다."
            ),
        },
        "target_series": {
            "name": series_name,
            "unit": "°C",
        },
        "narrative_plan": narrative_plan,
        "basis_label": basis_label,
        "detection": detection,
        "comparison_window": comparison_window,
        "representative_anomaly": representative,
        "anomaly_segments": anomaly_segments,
        "evidence_summary": _evidence_summary(
            exact_values=exact_values,
            detection=detection,
            representative=representative,
            anomaly_segments=anomaly_segments,
            context_events=context_events,
            occupancy_context=occupancy_context,
        ),
        "decision_boundary": _decision_boundary(cause_candidates, occupancy_context),
        "safety_escalation_policy": safety_policy,
        "data_quality": _data_quality(detection, comparison_window),
        "context_events": context_events,
        "occupancy_context": occupancy_context or {"available": False},
        "cause_candidates": cause_candidates,
        "operator_next_steps": _operator_next_steps(
            cause_candidates,
            context_events,
            occupancy_context,
            safety_policy,
        ),
        "small_llm_guidance": _small_llm_guidance(
            exact_values,
            copy_fields=copy_fields,
            narrative_plan=narrative_plan,
            occupancy_context=occupancy_context,
            safety_policy=safety_policy,
        ),
        "reasoning_guardrails": [
            f"{basis_label} 밖 이탈은 모델 판정이며 원인을 확정하지 않는다.",
            (
                "여러 이상 구간이 있으면 anomaly_segments와 segment_summary를 사용해 "
                "각 구간을 빠뜨리지 않는다."
            ),
            (
                "context_events는 이상 구간 인접 입력 이벤트만 포함하며 "
                "원인 후보를 좁히는 근거로만 사용한다."
            ),
            (
                "occupancy_context는 원인이 아니라 재실/부재에 따른 사용자 주의, "
                "알림 우선순위, 확인 방향을 정하는 생활 상태 맥락으로만 사용한다."
            ),
            "payload에 없는 센서명, 온도값, 시간, 원인, 조치 내역을 만들지 않는다.",
            "exact_output_values의 숫자/단위/시간 문자열을 재계산하거나 반올림하지 않는다.",
            (
                "시간은 exact_output_values의 한국어 날짜/시간 표기만 사용하고 "
                "ISO timestamp를 쓰지 않는다."
            ),
            "cause_candidate는 확정 원인이 아니라 참고 가능한 후보 해석 문장으로만 표현한다.",
            (
                "detector 내부 점수나 비율 표현을 쓰지 않고 "
                "temperature_deviation과 segment_evidence_summary의 °C 표현만 사용한다."
            ),
            (
                "재실 중 방해 최소화는 기본 원칙이지만 안전 위험 가능성이 있으면 "
                "즉시 알림/현장 확인이 우선이다."
            ),
            (
                "화재는 확정 원인으로 쓰지 않는다. 화재/연기/과열 같은 명시적 단서나 "
                "실내 온도로 보기 어려운 극단적 고온이 있을 때만 '가능성을 배제할 수 없음' "
                "수준으로 표현한다."
            ),
        ],
    }
    return {
        "schema_version": _SCHEMA_VERSION,
        "system": (
            "You write concise Korean operator briefs for a temperature anomaly demo. "
            "Use only the supplied facts. Separate observed temperature, model judgment, "
            "and candidate causes. Copy exact_output_values verbatim for numbers, units, "
            "times, ranges, labels, cause candidates, and occupancy attention. Use occupancy "
            "only as user attention/notification context, never as a root cause. Apply "
            "safety_escalation_policy: if supplied facts support possible fire, smoke, "
            "overheating, or an urgent safety risk, immediate notification/checking outranks "
            "disturbance minimization. Do not invent root causes, sensors, timestamps, "
            "thresholds, actions, or confirmed safety claims."
        ),
        "user": {
            "instruction": (
                "facts.narrative_plan 순서대로 이상온도 탐지 결과를 2~3문장으로 설명하라. "
                "1문장은 대표 이상 시점, 관측 온도, 기준 범위와 이탈 방향을 말한다. "
                f"2문장은 이상 구간 수, 구간별 요약, {basis_label} 기준 이탈 온도를 말한다. "
                "마지막 문장은 입력 context와 원인 후보를 확정하지 않고 후보 해석으로만 말한다. "
                "재실/부재 정보가 있으면 원인이 아니라 사용자 주의/알림 맥락으로만 활용하라. "
                "다만 safety_escalation_policy가 routine이 아니면 사용자 방해 최소화보다 "
                "즉시 알림과 현장 확인을 우선순위로 설명하라. 화재는 확정하지 말고 "
                "가능성을 배제하지 않는 수준으로만 표현하라. "
                "숫자, 단위, 시간, 구간, 원인 후보는 exact_output_values 문자열을 그대로 복사하라. "
                "ISO timestamp, JSON field name, backend/model metadata는 출력하지 말라."
            ),
            "facts": facts,
            "output_contract": {
                "language": "ko",
                "tone": "demo_operator_brief",
                "must_copy_exact_values": copy_fields,
                "sentence_plan": narrative_plan["sentence_order"],
                "must_include": must_include,
                "must_not_include": _MUST_NOT_INCLUDE,
            },
        },
    }


def _exact_output_values(
    *,
    status: str,
    label: str,
    representative: dict[str, Any] | None,
    anomaly_count: int,
    anomaly_point_count: int,
    anomaly_segments: list[dict[str, Any]],
    context_events: list[dict[str, Any]],
    detection: dict[str, Any],
    comparison_window: dict[str, Any],
    cause_candidates: list[dict[str, Any]],
    occupancy_context: dict[str, Any] | None,
    safety_policy: dict[str, Any],
) -> dict[str, str]:
    if representative:
        observed = _format_celsius(representative.get("actual_c"))
        band = _format_band(representative.get("low_c"), representative.get("high_c"))
        direction = _overall_direction_label(anomaly_segments, representative)
        time = _format_korean_timestamp(
            representative.get("timestamp") or f"step {representative.get('index')}"
        )
        temperature_deviation = _format_temperature_deviation(
            representative.get("temperature_deviation_c"),
            representative.get("direction"),
        )
    else:
        observed = "없음"
        band = "없음"
        direction = "정상"
        time = "없음"
        temperature_deviation = "없음"
    first_cause = cause_candidates[0] if cause_candidates else {}
    return {
        "status": status,
        "operator_priority": _operator_priority(status),
        "label": label,
        "anomaly_count": f"{anomaly_count}개",
        "anomaly_point_count": f"{anomaly_point_count}개 시점",
        "anomaly_duration_summary": _segment_duration_summary_text(anomaly_segments),
        "segment_summary": _segment_summary_text(anomaly_segments),
        "segment_evidence_summary": _segment_evidence_summary_text(anomaly_segments),
        "representative_time": time,
        "observed_temperature": observed,
        "reference_band": band,
        "direction": direction,
        "temperature_deviation": temperature_deviation,
        "detection_basis": str(detection.get("basis") or "없음"),
        "comparison_window": _comparison_window_text(comparison_window),
        "primary_context": _context_event_text(context_events[0]) if context_events else "없음",
        "cause_candidate": str(first_cause.get("candidate") or "원인 후보 없음"),
        "cause_certainty": _certainty_text(first_cause.get("certainty")),
        "occupancy_state": _occupancy_state_text(occupancy_context),
        "occupancy_attention": _occupancy_attention_text(occupancy_context, safety_policy),
        "safety_escalation": _safety_escalation_text(safety_policy),
    }


def _narrative_plan(
    *,
    exact_values: dict[str, str],
    basis_label: str,
    context_events: list[dict[str, Any]],
    cause_candidates: list[dict[str, Any]],
    occupancy_context: dict[str, Any] | None,
    safety_policy: dict[str, Any],
) -> dict[str, Any]:
    safety_level = str(safety_policy.get("level") or "routine")
    if occupancy_context and context_events:
        context_role = (
            "입력 context는 원인 후보로만 제시하고, 재실/부재 정보는 "
            "사용자 주의/알림 맥락으로 분리해 제시"
        )
    elif occupancy_context:
        context_role = (
            "재실/부재 정보는 원인이 아니라 사용자 주의/알림 맥락으로 제시하고, "
            "추가 context가 없으면 반복 발생/센서 주변 조건 확인을 제시"
        )
    elif context_events:
        context_role = "입력 context와 시간 관계를 원인 후보로만 제시"
    else:
        context_role = "추가 context가 없음을 전제로 반복 발생/센서 주변 조건 확인을 제시"
    certainty = (
        str(cause_candidates[0].get("certainty") or "candidate_not_confirmed")
        if cause_candidates
        else "candidate_not_confirmed"
    )
    context_candidate_fields = [
        "primary_context",
        "cause_candidate",
        "cause_certainty",
    ]
    if occupancy_context:
        context_candidate_fields.extend(["occupancy_state", "occupancy_attention"])
    if safety_level != "routine":
        context_candidate_fields.append("safety_escalation")
        context_role = (
            f"{context_role}. 안전 위험 가능성이 있으면 재실 방해 최소화보다 "
            "즉시 알림/현장 확인을 우선한다"
        )
    return {
        "goal": "관측 사실, 모델 판정, 원인 후보를 분리한 짧은 운영자 설명",
        "sentence_order": [
            {
                "role": "finding",
                "must_use_exact_fields": [
                    "representative_time",
                    "observed_temperature",
                    "reference_band",
                    "direction",
                ],
                "purpose": f"대표 시점의 실측 온도가 {basis_label} 밖으로 벗어났음을 설명",
            },
            {
                "role": "evidence",
                "must_use_exact_fields": [
                    "anomaly_duration_summary",
                    "segment_evidence_summary",
                    "detection_basis",
                    "temperature_deviation",
                ],
                "purpose": "전체 구간 수, 구간별 관측 범위, 기준 이탈 온도를 요약",
            },
            {
                "role": "context_candidate",
                "must_use_exact_fields": context_candidate_fields,
                "purpose": context_role,
                "certainty": certainty,
            },
        ],
        "style": {
            "sentence_count": "2~3",
            "voice": "담백한 운영자 브리프",
            "avoid": [
                "템플릿 반복",
                "내부 필드명",
                "원인 확정",
                "payload에 없는 조치",
            ],
        },
        "primary_context": exact_values.get("primary_context"),
        "candidate_cause": exact_values.get("cause_candidate"),
        "occupancy_attention": exact_values.get("occupancy_attention"),
    }


def _copy_verbatim_fields(exact_values: dict[str, str]) -> list[str]:
    fields = list(_COPY_VERBATIM_FIELDS)
    for field in _OPTIONAL_COPY_VERBATIM_FIELDS:
        value = str(exact_values.get(field) or "").strip()
        if value and value != "없음":
            fields.append(field)
    return fields


def _overall_direction_label(
    anomaly_segments: list[dict[str, Any]],
    representative: dict[str, Any] | None,
) -> str:
    labels = [
        str(segment.get("direction_label") or "").strip()
        for segment in anomaly_segments
        if str(segment.get("direction_label") or "").strip()
    ]
    labels = [label for label in labels if label not in {"이탈", "정상"}]
    unique_labels = list(dict.fromkeys(labels))
    if len(unique_labels) == 1:
        return unique_labels[0]
    if len(unique_labels) > 1:
        return "혼합"
    if representative:
        return _direction_label(str(representative.get("direction") or "outlier"))
    return "정상"


def _evidence_summary(
    *,
    exact_values: dict[str, str],
    detection: dict[str, Any],
    representative: dict[str, Any] | None,
    anomaly_segments: list[dict[str, Any]],
    context_events: list[dict[str, Any]],
    occupancy_context: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    evidence = [
        {
            "type": "model_detection",
            "summary": (
                f"{exact_values['representative_time']} {exact_values['observed_temperature']}가 "
                f"{exact_values['reference_band']} {exact_values['detection_basis']} 기준을 "
                f"{exact_values['direction']} 방향으로 벗어남"
            ),
            "allowed_use": "이상온도 탐지 근거 설명",
            "source_fields": [
                "representative_anomaly",
                "detection",
                "exact_output_values",
            ],
        }
    ]
    if representative and representative.get("temperature_deviation_c") is not None:
        evidence.append(
            {
                "type": "temperature_deviation",
                "summary": f"대표 기준 이탈 온도 {exact_values['temperature_deviation']}",
                "allowed_use": "기준 범위 밖 온도 차이 설명",
                "source_fields": ["representative_anomaly.temperature_deviation_c"],
            }
        )
    if anomaly_segments:
        evidence.append(
            {
                "type": "anomaly_segments",
                "summary": exact_values["segment_summary"],
                "allowed_use": "여러 이상 구간을 누락 없이 설명",
                "source_fields": ["anomaly_segments", "exact_output_values.segment_summary"],
            }
        )
    if context_events:
        evidence.append(
            {
                "type": "context_event",
                "summary": exact_values["primary_context"],
                "allowed_use": "원인 후보를 좁히는 context로만 사용",
                "source_fields": ["context_events"],
            }
        )
    if occupancy_context:
        evidence.append(
            {
                "type": "occupancy_context",
                "summary": (
                    f"{exact_values['occupancy_state']} · "
                    f"{exact_values['occupancy_attention']}"
                ),
                "allowed_use": (
                    "재실/부재에 따른 사용자 주의와 알림 우선순위 판단. "
                    "온도 이상 원인으로 단정하지 않는다."
                ),
                "source_fields": [
                    "occupancy_context",
                    "exact_output_values.occupancy_state",
                    "exact_output_values.occupancy_attention",
                ],
            }
        )
    if detection.get("coverage"):
        coverage = detection["coverage"]
        evidence.append(
            {
                "type": "coverage",
                "summary": (
                    f"비교 {coverage.get('matched_points')}개, "
                    f"length_mismatch={coverage.get('length_mismatch')}"
                ),
                "allowed_use": "탐지 신뢰도 보조 설명",
                "source_fields": ["detection.coverage"],
            }
        )
    return evidence


def _decision_boundary(
    cause_candidates: list[dict[str, Any]],
    occupancy_context: dict[str, Any] | None,
) -> dict[str, Any]:
    observed_facts = [
        "actual_window 또는 observed에 들어온 실측 온도와 timestamp",
        "context_events에 들어온 이벤트명과 이벤트 timestamp",
    ]
    if occupancy_context:
        observed_facts.append(
            "paired_occupancy_probability에 들어온 평균 재실 확률, 재실 판정 비율, 전환 이벤트"
        )
    return {
        "observed_facts": observed_facts,
        "model_inference": [
            (
                "TSFM rolling forecast band, sliding context quantile band, "
                "또는 expected_range 밖 이탈 여부"
            ),
            "temperature_deviation_c와 status",
        ],
        "candidate_causes": [
            {
                "candidate": item.get("candidate"),
                "certainty": item.get("certainty"),
                "rule": "원인 후보로만 표현하고 확정 원인으로 쓰지 않는다.",
            }
            for item in cause_candidates
        ],
        "not_allowed_claims": [
            "확정 원인",
            "센서 고장 단정",
            "설비/HVAC/화재/안전 위험 확정",
            "재실/부재 상태만으로 온도 이상 원인 단정",
            "payload에 없는 추가 센서 또는 현장 조치",
        ],
    }


def _data_quality(
    detection: dict[str, Any],
    comparison_window: dict[str, Any],
) -> dict[str, Any]:
    coverage = detection.get("coverage") if isinstance(detection.get("coverage"), dict) else {}
    method = str(detection.get("method") or "")
    return {
        "status": "usable_for_demo",
        "window_mode": comparison_window.get("mode"),
        "matched_points": coverage.get("matched_points"),
        "length_mismatch": coverage.get("length_mismatch", False),
        "detection_basis_source": (
            "TSFM rolling 1-step forecast band temperature deviation"
            if method == "rolling_forecast_quantile_band"
            else (
                "sliding context band temperature deviation"
                if coverage
                else "context expected range"
            )
        ),
        "limitations": [
            "데모용 탐지 결과이며 현장 원인 확정에는 추가 센서/이벤트 검증이 필요하다.",
        ],
    }


def _operator_next_steps(
    cause_candidates: list[dict[str, Any]],
    context_events: list[dict[str, Any]],
    occupancy_context: dict[str, Any] | None,
    safety_policy: dict[str, Any],
) -> list[dict[str, str]]:
    safety_level = str(safety_policy.get("level") or "routine")
    if safety_level != "routine":
        steps = [
            (
                "안전 알림",
                "안전 위험 가능성을 배제하지 않고 즉시 알림과 현장 확인을 우선한다.",
            )
        ]
    else:
        steps = []
    if context_events:
        steps.extend(
            [
                ("입력 이벤트 확인", "입력 이벤트와 대표 이상 시점의 시간 관계를 대조한다."),
                ("센서 주변 확인", "입력 이벤트가 센서 주변 환경에 준 영향을 확인한다."),
            ]
        )
    else:
        steps.extend(
            [
                ("반복 발생 확인", "같은 시간대나 같은 센서에서 반복 이탈이 있는지 확인한다."),
                ("센서 주변 확인", "센서 주변 열원/냉원/설치 위치 변화를 확인한다."),
            ]
        )
    if occupancy_context:
        steps.insert(1, _occupancy_next_step(occupancy_context))
    if context_events:
        steps.append(("context 재확인", "context 이벤트는 원인 후보 근거이지 확정 원인이 아니다."))
    return [{"label": label, "description": description} for label, description in steps[:4]]


def _small_llm_guidance(
    exact_values: dict[str, str],
    *,
    copy_fields: list[str],
    narrative_plan: dict[str, Any],
    occupancy_context: dict[str, Any] | None,
    safety_policy: dict[str, Any],
) -> dict[str, Any]:
    writing_hints = [
        "narrative_plan.sentence_order를 따르되 문장 골격은 자연스럽게 작성한다.",
        (
            "원인 후보는 확정하지 않되, 입력 이벤트가 온도 변화와 맞물린 경우 "
            "'우선 검토할 원인 후보'처럼 분석 결과로 읽히게 표현한다."
        ),
        "입력 이벤트가 있으면 이벤트명과 이상 시점의 시간 관계를 짧게 연결한다.",
        "ISO timestamp, JSON field name, backend/model metadata는 출력하지 않는다.",
    ]
    validation_checklist = [
        "모든 숫자/단위/시간은 exact_output_values 문자열과 일치해야 한다.",
        "원인은 확정 표현 없이 후보로만 말해야 한다.",
        "마크다운, JSON, field name을 출력하지 않아야 한다.",
    ]
    if occupancy_context:
        writing_hints.insert(
            3,
            (
                "재실/부재 정보는 원인 후보가 아니라 사용자 주의/알림 맥락이다. "
                "exact_output_values.occupancy_attention 문구를 그대로 사용한다."
            ),
        )
        validation_checklist.append(
            "occupancy_attention은 원인 단정 없이 사용자 주의/알림 맥락으로만 표현해야 한다."
        )
    if str(safety_policy.get("level") or "routine") != "routine":
        writing_hints.insert(
            3,
            (
                "안전 위험 가능성이 있으면 재실 중 방해 최소화보다 즉시 알림과 현장 확인을 "
                "우선한다. 단, 화재는 확정하지 않고 가능성으로만 말한다."
            ),
        )
        validation_checklist.append(
            "safety_escalation은 확정 원인이 아니라 안전 우선 확인 맥락으로 표현해야 한다."
        )
    return {
        "copy_verbatim_from": "facts.exact_output_values",
        "copy_verbatim_fields": copy_fields,
        "writing_hints": writing_hints,
        "write_order": narrative_plan["sentence_order"],
        "avoid_phrases": [
            "관련 공간 상태 변화는 context 기반 후보",
            "context 기반 후보이며",
            "템플릿처럼 같은 문장 반복",
        ],
        "validation_checklist": validation_checklist,
    }


def _anomaly_point_count(
    assessment: dict[str, Any] | None,
    anomaly_events: list[UsecaseEvent],
    explicit_count: int | None,
) -> int:
    if explicit_count is not None:
        return max(0, int(explicit_count))
    if assessment:
        count = assessment.get("anomaly_point_count")
        if isinstance(count, int):
            return max(0, count)
        return sum(
            1
            for item in assessment.get("comparisons", [])
            if item.get("direction") != "normal"
        )
    return len(anomaly_events)


def _inference_detection_fields(
    assessment: dict[str, Any] | None,
    context: dict[str, Any],
) -> dict[str, Any]:
    if assessment:
        band = assessment.get("band", {})
        basis_label = _assessment_basis_label(assessment)
        interval_label = _prediction_interval_label(
            band.get("low_key"),
            band.get("high_key"),
            include_quantiles=True,
            basis_label=basis_label,
        )
        method = str(assessment.get("method", "sliding_context_quantile_band"))
        semantics = (
            "실측값이 TSFM rolling 1-step 예측 quantile band 경계 밖으로 "
            "몇 °C 벗어났는지 나타낸 온도 차이다."
            if method == "rolling_forecast_quantile_band"
            else (
                "실측값이 sliding context quantile 기준 구간 경계 밖으로 "
                "몇 °C 벗어났는지 나타낸 온도 차이다."
            )
        )
        return {
            "method": method,
            "basis": f"{interval_label} 밖",
            "max_temperature_deviation_c": round(
                float(assessment.get("max_breach_delta_c") or 0.0),
                4,
            ),
            "temperature_deviation_name": "degrees_outside_reference_band",
            "temperature_deviation_semantics": semantics,
            "coverage": assessment.get("coverage", {}),
            "forecast_metadata": _compact_forecast_metadata(
                assessment.get("forecast_metadata")
            ),
        }
    expected = (
        context.get("expected_range")
        if isinstance(context.get("expected_range"), dict)
        else {}
    )
    return {
        "method": "context_expected_range",
        "basis": _format_band(expected.get("low"), expected.get("high")),
        "max_temperature_deviation_c": None,
    }


def _compact_forecast_metadata(metadata: Any) -> dict[str, Any] | None:
    if not isinstance(metadata, dict):
        return None
    compact = {
        key: metadata.get(key)
        for key in (
            "forecast_count",
            "horizon",
        )
        if metadata.get(key) is not None
    }
    masking = metadata.get("adaptive_nan_masking")
    if isinstance(masking, dict):
        records = masking.get("records")
        masked_indexes = masking.get("masked_indexes")
        compact["adaptive_nan_masking"] = {
            "enabled": masking.get("enabled") is True,
            "policy": masking.get("policy"),
            "masked_point_count": int(masking.get("masked_point_count") or 0),
            "record_count": len(records) if isinstance(records, list) else 0,
            "masked_index_count": (
                len(masked_indexes) if isinstance(masked_indexes, list) else 0
            ),
        }
    return compact


def _comparison_window(
    context: dict[str, Any],
    assessment: dict[str, Any] | None,
) -> dict[str, Any]:
    if assessment:
        actual = assessment.get("actual_window", {})
        values = actual.get("values") if isinstance(actual.get("values"), list) else []
        timestamps = actual.get("timestamps") if isinstance(actual.get("timestamps"), list) else []
        return {
            "mode": (
                "rolling_forecast_holdout"
                if _assessment_uses_forecast(assessment)
                else "sliding_context_holdout"
            ),
            "start_index": actual.get("start_index"),
            "points": len(values),
            "start_timestamp": timestamps[0] if timestamps else None,
            "end_timestamp": timestamps[-1] if timestamps else None,
        }
    return {
        "mode": "context_observed_event",
        "context_points": context.get("context_points"),
        "holdout_points": context.get("holdout_points"),
    }


def _comparison_window_text(window: dict[str, Any]) -> str:
    start_ts = window.get("start_timestamp")
    end_ts = window.get("end_timestamp")
    if start_ts and end_ts:
        return f"{start_ts}~{end_ts}"
    start_index = window.get("start_index")
    points = window.get("points")
    if start_index is not None and points is not None:
        return f"step {start_index}부터 {points}개"
    context_points = window.get("context_points")
    holdout_points = window.get("holdout_points")
    if context_points is not None or holdout_points is not None:
        return f"context {context_points or 0}개, holdout {holdout_points or 0}개"
    return "없음"


def _operator_priority(status: str) -> str:
    return {
        "critical": "즉시 확인",
        "warning": "우선 확인",
        "ok": "모니터링",
    }.get(status, "확인")


def _certainty_text(certainty: Any) -> str:
    return {
        "context_supported_candidate_not_confirmed": "확정 판단 아님",
        "candidate_not_confirmed": "확정 판단 아님",
    }.get(str(certainty or ""), "확정 판단 아님")


def _format_score(value: Any) -> str:
    number = _float_or_none(value)
    return "없음" if number is None else f"{number:.2f}x"


def _representative_anomaly(
    assessment: dict[str, Any] | None,
    context: dict[str, Any],
    events: list[UsecaseEvent],
) -> dict[str, Any] | None:
    if assessment:
        comparisons = [
            item for item in assessment.get("comparisons", []) if item.get("direction") != "normal"
        ]
        if comparisons:
            selected = max(comparisons, key=lambda item: float(item.get("breach_score") or 0.0))
            return _comparison_to_fact(selected)
    if not events:
        return None
    selected_event = events[0]
    expected = _expected_range(context)
    return {
        "index": selected_event.index,
        "timestamp": _observed_timestamp(context),
        "actual_c": _round_float(selected_event.value),
        "low_c": expected.get("low_c") if expected else None,
        "high_c": expected.get("high_c") if expected else None,
            "reference_median_c": expected.get("median_c") if expected else None,
            "direction": _observed_direction(context) or "outlier",
            "temperature_deviation_c": None,
            "severity": selected_event.severity,
        }


def _compact_anomaly_segments(
    assessment: dict[str, Any] | None,
    events: list[UsecaseEvent],
) -> list[dict[str, Any]]:
    if assessment:
        summaries = assessment.get("segment_summaries")
        if isinstance(summaries, list):
            return [_segment_summary_to_fact(item) for item in summaries[:6]]
    return [
        {
            "segment_id": f"segment_{index}",
            "ordinal": index,
            "index_range": f"step {event.index}",
            "time_range": "",
            "point_count": 1,
            "point_count_text": "1개 시점",
            "duration_text": "",
            "direction": "outlier",
            "direction_label": "이탈",
            "observed_temperature": _format_celsius(event.value),
            "observed_temperature_range": _format_celsius(event.value),
            "reference_band": "없음",
            "temperature_deviation": "없음",
            "severity": event.severity,
        }
        for index, event in enumerate(events[:6], start=1)
    ]


def _segment_summary_to_fact(item: dict[str, Any]) -> dict[str, Any]:
    representative = (
        item.get("representative")
        if isinstance(item.get("representative"), dict)
        else {}
    )
    raw_direction = str(item.get("direction") or representative.get("direction") or "outlier")
    direction_label = _direction_label(raw_direction)
    reference_label = (
        "예측 band 범위"
        if representative.get("forecast_median") is not None
        else "context 기준 범위"
    )
    return {
        "segment_id": item.get("segment_id"),
        "ordinal": item.get("ordinal"),
        "index_range": item.get("index_range"),
        "time_range": item.get("time_range") or "",
        "point_count": item.get("point_count"),
        "point_count_text": f"{int(item.get('point_count') or 0)}개 시점",
        "duration_text": str(item.get("duration_text") or ""),
        "direction": direction_label,
        "direction_label": direction_label,
        "observed_temperature": _format_celsius(item.get("representative_actual")),
        "observed_temperature_range": _format_celsius_range(
            item.get("observed_min"),
            item.get("observed_max"),
            fallback=item.get("representative_actual"),
        ),
        "reference_band": _format_band(
            item.get("reference_low"),
            item.get("reference_high"),
        ),
        "reference_label": reference_label,
        "temperature_deviation": _format_temperature_deviation(
            item.get("max_breach_delta_c"),
            raw_direction,
        ),
        "severity": item.get("severity"),
        "representative_time": (
            item.get("representative_timestamp")
            or item.get("time_range")
            or item.get("index_range")
        ),
    }


def _segment_summary_text(segments: list[dict[str, Any]]) -> str:
    if not segments:
        return "없음"
    pieces = []
    for segment in segments[:4]:
        ordinal = segment.get("ordinal") or len(pieces) + 1
        range_text = segment.get("time_range") or segment.get("index_range") or "구간"
        duration = segment.get("duration_text") or segment.get("point_count_text")
        pieces.append(
            f"{ordinal}구간 {range_text} {duration} "
            f"{segment.get('direction_label')} 대표 {segment.get('observed_temperature')}"
        )
    if len(segments) > 4:
        pieces.append(f"외 {len(segments) - 4}개 구간")
    return "; ".join(pieces)


def _segment_duration_summary_text(segments: list[dict[str, Any]]) -> str:
    if not segments:
        return "0개 구간"
    durations = [
        str(segment.get("duration_text") or "").strip()
        for segment in segments
        if str(segment.get("duration_text") or "").strip()
    ]
    if durations and len(durations) == len(segments):
        if len(segments) == 1:
            return f"1개 구간 ({durations[0]})"
        duration_summary = ", ".join(
            f"{index}구간 {duration}"
            for index, duration in enumerate(durations, start=1)
        )
        return f"{len(segments)}개 구간 ({duration_summary})"
    point_count = sum(
        int(segment.get("point_count") or 0)
        for segment in segments
    )
    return f"{len(segments)}개 구간 ({point_count}개 시점)"


def _segment_evidence_summary_text(segments: list[dict[str, Any]]) -> str:
    if not segments:
        return "없음"
    pieces = []
    for segment in segments[:4]:
        ordinal = segment.get("ordinal") or len(pieces) + 1
        range_text = segment.get("time_range") or segment.get("index_range") or ""
        observed = segment.get("observed_temperature_range") or "없음"
        band = segment.get("reference_band") or "없음"
        reference_label = segment.get("reference_label") or "context 기준 범위"
        deviation = segment.get("temperature_deviation") or "없음"
        prefix = f"{ordinal}구간 {range_text}".strip()
        pieces.append(
            f"{prefix} 관측 {observed}, {reference_label} {band}보다 최대 {deviation}"
        )
    if len(segments) > 4:
        pieces.append(f"외 {len(segments) - 4}개 구간")
    return "; ".join(pieces)


def _comparison_to_fact(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "index": item.get("index"),
        "timestamp": item.get("timestamp") or None,
        "actual_c": _round_float(item.get("actual")),
        "low_c": _round_float(item.get("low")),
        "high_c": _round_float(item.get("high")),
        "reference_median_c": _round_float(item.get("context_median")),
        "forecast_median_c": _round_float(item.get("forecast_median")),
        "direction": item.get("direction"),
        "temperature_deviation_c": _round_float(item.get("breach_delta_c"), digits=4),
    }


def _compact_context_events(
    context: dict[str, Any],
    *,
    anomaly_assessment: dict[str, Any] | None = None,
    anomaly_events: list[UsecaseEvent] | None = None,
    representative: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    raw_events = context.get("events")
    if not isinstance(raw_events, list):
        return []
    windows = _context_event_adjacency_windows(
        anomaly_assessment,
        anomaly_events or [],
        representative,
    )
    compact = []
    for event in raw_events:
        if not isinstance(event, dict):
            continue
        if windows and not _is_context_event_adjacent(event, windows):
            continue
        if not windows and (anomaly_assessment is not None or anomaly_events is not None):
            continue
        event_text = _context_event_name(event)
        if not event_text:
            continue
        compact.append(
            {
                "source": "provided_input_context",
                "event": event_text,
                "timestamp": event.get("timestamp"),
            }
        )
    return compact[:4]


def _compact_occupancy_context(context: dict[str, Any]) -> dict[str, Any] | None:
    raw = context.get("paired_occupancy_probability")
    if not isinstance(raw, dict):
        return None
    average = _probability_or_none(raw.get("average_p_occupy"))
    occupied_ratio = _probability_or_none(raw.get("occupied_point_ratio"))
    threshold = _probability_or_none(raw.get("threshold"))
    threshold = 0.5 if threshold is None else threshold
    events = _compact_occupancy_events(raw.get("events"))
    if average is None and occupied_ratio is None and not events:
        return None
    state = _occupancy_state(average, occupied_ratio, threshold)
    state_label = {
        "occupied": "재실 가능성 높음",
        "unoccupied": "비재실 가능성 높음",
        "mixed": "재실/부재 혼재",
    }[state]
    return {
        "available": True,
        "source": "paired_occupancy_probability",
        "source_id": raw.get("source_id"),
        "scope": "temperature_anomaly_target_window",
        "start_index": raw.get("start_index"),
        "end_index": raw.get("end_index"),
        "threshold": threshold,
        "average_p_occupy": average,
        "occupied_point_ratio": occupied_ratio,
        "state": state,
        "state_label": state_label,
        "events": events,
        "allowed_use": (
            "사용자가 현장에 있을 가능성에 따른 주의/알림 맥락. "
            "온도 이상 원인으로 단정하지 않는다."
        ),
    }


def _compact_occupancy_events(raw_events: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_events, list):
        return []
    events: list[dict[str, Any]] = []
    for raw in raw_events:
        if not isinstance(raw, dict):
            continue
        timestamp = raw.get("aligned_timestamp") or raw.get("timestamp")
        label = _occupancy_event_label(raw.get("label") or raw.get("type"))
        probability = _probability_or_none(raw.get("p_occupy"))
        if not label and not timestamp and probability is None:
            continue
        events.append(
            {
                "timestamp": timestamp,
                "time": _short_timestamp_time(str(timestamp or "")),
                "label": label or "재실 상태 이벤트",
                "type": raw.get("type"),
                "p_occupy": probability,
            }
        )
    return events[:4]


def _occupancy_state(
    average: float | None,
    occupied_ratio: float | None,
    threshold: float,
) -> str:
    if occupied_ratio is not None:
        if occupied_ratio >= 0.7:
            return "occupied"
        if occupied_ratio <= 0.3:
            return "unoccupied"
        return "mixed"
    if average is None:
        return "mixed"
    if average >= min(1.0, threshold + 0.1):
        return "occupied"
    if average <= max(0.0, threshold - 0.1):
        return "unoccupied"
    return "mixed"


def _occupancy_state_text(occupancy_context: dict[str, Any] | None) -> str:
    if not occupancy_context:
        return "없음"
    pieces = [str(occupancy_context.get("state_label") or "재실/부재 정보")]
    average = _probability_or_none(occupancy_context.get("average_p_occupy"))
    occupied_ratio = _probability_or_none(occupancy_context.get("occupied_point_ratio"))
    metrics = []
    if average is not None:
        metrics.append(f"평균 재실 확률 {_format_probability_percent(average)}")
    if occupied_ratio is not None:
        metrics.append(f"재실 판정 {_format_probability_percent(occupied_ratio)}")
    if metrics:
        pieces.append(f"({', '.join(metrics)})")
    return "".join(pieces)


def _occupancy_attention_text(
    occupancy_context: dict[str, Any] | None,
    safety_policy: dict[str, Any] | None = None,
) -> str:
    if not occupancy_context:
        return "없음"
    safety_level = str((safety_policy or {}).get("level") or "routine")
    state = str(occupancy_context.get("state") or "mixed")
    if safety_level in {"immediate_safety_escalation", "safety_watch"}:
        if state == "occupied":
            return (
                "재실 가능성이 높지만 안전 위험 가능성을 배제할 수 없어 "
                "즉시 알림과 현장 확인을 우선하도록 안내합니다."
            )
        if state == "unoccupied":
            return (
                "비재실 가능성이 높지만 안전 위험 가능성을 배제할 수 없어 "
                "즉시 원격 알림과 실내 상태 확인을 우선하도록 안내합니다."
            )
        return (
            "재실/부재가 혼재되어도 안전 위험 가능성이 있으면 즉시 알림과 "
            "현장 확인을 우선하도록 안내합니다."
        )
    if state == "occupied":
        return (
            "재실 가능성이 높아 사용자 방해를 최소화하면서 체감 온도 변화와 "
            "불편 여부를 확인하도록 안내합니다."
        )
    if state == "unoccupied":
        return (
            "비재실 가능성이 높아 원격 알림과 실내 상태를 확인하고 "
            "장시간 방치 여부를 점검하도록 안내합니다."
        )
    return (
        "재실/부재가 혼재되어 전환 시점과 이상 온도 시점을 함께 확인하도록 안내합니다."
    )


def _occupancy_next_step(occupancy_context: dict[str, Any]) -> tuple[str, str]:
    state = str(occupancy_context.get("state") or "mixed")
    if state == "occupied":
        return (
            "재실 사용자 확인",
            "재실 가능성이 높으므로 사용자 방해를 최소화하면서 "
            "체감 온도 변화와 불편 여부를 확인한다.",
        )
    if state == "unoccupied":
        return ("부재 상태 알림", "비재실 가능성이 높으므로 원격 알림과 실내 상태를 우선 확인한다.")
    return ("재실 전환 확인", "재실/부재 전환 시점과 온도 이상 시점이 겹치는지 확인한다.")


def _occupancy_event_label(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    upper = text.upper()
    if "ENTER" in upper or "귀가" in text or "재실" in text:
        return "귀가/재실 전환"
    if "LEAVE" in upper or "외출" in text or "부재" in text:
        return "외출/부재 전환"
    if upper == "STAY" or "유지" in text:
        return "재실 상태 유지"
    return text


def _probability_or_none(value: Any) -> float | None:
    number = _float_or_none(value)
    if number is None:
        return None
    if 1 < number <= 100:
        number /= 100
    return max(0.0, min(1.0, number))


def _format_probability_percent(value: float) -> str:
    return f"{value * 100:.1f}%"


def _cause_candidates(
    context_events: list[dict[str, Any]],
    representative: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    if context_events:
        candidates.append(
            {
                "candidate": _context_event_candidate(context_events[0], representative),
                "evidence": _cause_evidence(context_events, representative),
                "certainty": "context_supported_candidate_not_confirmed",
            }
        )
    if not candidates:
        candidates.append(
            {
                "candidate": "국소 환경 변화 또는 센서 주변 조건 변화",
                "evidence": [
                    "예측/기준 구간 밖 온도 이탈",
                    "확정 원인을 판단할 추가 context는 없음",
                ],
                "certainty": "candidate_not_confirmed",
            }
        )
    return candidates


def _context_event_adjacency_windows(
    assessment: dict[str, Any] | None,
    anomaly_events: list[UsecaseEvent],
    representative: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    windows: list[dict[str, Any]] = []
    summaries = (
        assessment.get("segment_summaries")
        if isinstance(assessment, dict)
        else None
    )
    if isinstance(summaries, list):
        for summary in summaries:
            if not isinstance(summary, dict):
                continue
            windows.append(
                {
                    "start_index": _int_or_none(summary.get("start_index")),
                    "end_index": _int_or_none(summary.get("end_index")),
                    "start_time": _parse_prompt_datetime(summary.get("start_timestamp")),
                    "end_time": _parse_prompt_datetime(summary.get("end_timestamp")),
                }
            )
        windows = _valid_context_event_windows(windows)
    if not windows:
        for event in anomaly_events:
            event_time = _parse_prompt_datetime(event.timestamp)
            windows.append(
                {
                    "start_index": event.index,
                    "end_index": event.index,
                    "start_time": event_time,
                    "end_time": event_time,
                }
            )
        windows = _valid_context_event_windows(windows)
    if not windows and representative:
        representative_time = _parse_prompt_datetime(representative.get("timestamp"))
        representative_index = _int_or_none(representative.get("index"))
        windows.append(
            {
                "start_index": representative_index,
                "end_index": representative_index,
                "start_time": representative_time,
                "end_time": representative_time,
            }
        )
        windows = _valid_context_event_windows(windows)
    return windows


def _valid_context_event_windows(windows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        window
        for window in windows
        if window.get("start_index") is not None
        or window.get("end_index") is not None
        or window.get("start_time") is not None
        or window.get("end_time") is not None
    ]


def _is_context_event_adjacent(event: dict[str, Any], windows: list[dict[str, Any]]) -> bool:
    event_time = _parse_prompt_datetime(event.get("timestamp"))
    event_index = _int_or_none(event.get("index"))
    for window in windows:
        start_index = window.get("start_index")
        end_index = window.get("end_index")
        if event_index is not None and (
            start_index is not None or end_index is not None
        ):
            low_index = start_index if start_index is not None else end_index
            high_index = end_index if end_index is not None else start_index
            if (
                low_index is not None
                and high_index is not None
                and low_index - _CONTEXT_EVENT_INDEX_MARGIN
                <= event_index
                <= high_index + _CONTEXT_EVENT_INDEX_MARGIN
            ):
                return True
        start_time = window.get("start_time")
        end_time = window.get("end_time")
        if event_time is not None and (start_time is not None or end_time is not None):
            low_time = start_time or end_time
            high_time = end_time or start_time
            if (
                low_time is not None
                and high_time is not None
                and low_time - _CONTEXT_EVENT_ADJACENCY
                <= event_time
                <= high_time + _CONTEXT_EVENT_ADJACENCY
            ):
                return True
    return False


def _cause_evidence(
    context_events: list[dict[str, Any]],
    representative: dict[str, Any] | None,
) -> list[str]:
    evidence = []
    event = next(iter(context_events), None)
    if event:
        evidence.append(_context_event_text(event))
    if representative:
        evidence.append(
            f"{_direction_label(str(representative.get('direction')))} 이상 "
            f"{_format_celsius(representative.get('actual_c'))}"
        )
    return evidence


def _context_event_candidate(
    event: dict[str, Any],
    representative: dict[str, Any] | None = None,
) -> str:
    event_text = _context_event_name(event)
    if not event_text:
        event_text = "입력 이벤트"
    direction = _direction_label(str(representative.get("direction"))) if representative else ""
    lower_event = event_text.lower()
    if any(term in lower_event or term in event_text for term in _SAFETY_CONTEXT_TERMS):
        return (
            f"{event_text} 시점과 온도 변화가 겹쳐 "
            "화재나 과열 가능성을 배제하지 않고 우선 확인할 안전 관련 후보입니다."
        )
    if "에어컨" in event_text or "aircon" in lower_event or "냉방" in event_text:
        if direction == "하락":
            return (
                f"{event_text} 시점과 온도 하락이 겹쳐 "
                "냉방 영향이 우선 검토할 원인 후보입니다."
            )
        return f"{event_text} 시점과 온도 변화가 겹쳐 냉방 영향이 우선 검토할 원인 후보입니다."
    if "난방" in event_text or "heating" in lower_event:
        if direction == "상승":
            return (
                f"{event_text} 시점과 온도 상승이 겹쳐 "
                "난방 영향이 우선 검토할 원인 후보입니다."
            )
        return f"{event_text} 시점과 온도 변화가 겹쳐 난방 영향이 우선 검토할 원인 후보입니다."
    if "창문" in event_text or "환기" in event_text or "window" in lower_event:
        if direction == "하락":
            return (
                f"{event_text} 이후 실내 온도 하락이 이어져 "
                "환기 영향이 우선 검토할 원인 후보입니다."
            )
        if direction == "상승":
            return (
                f"{event_text} 이후 실내 온도 상승이 이어져 "
                "환기 또는 외기 유입 영향이 우선 검토할 원인 후보입니다."
            )
        return f"{event_text} 이후 온도 변화가 이어져 환기 영향이 우선 검토할 원인 후보입니다."
    if (
        "냉장고" in event_text
        or "냉동고" in event_text
        or "가전" in event_text
        or "fridge" in lower_event
        or "refrigerator" in lower_event
        or "appliance" in lower_event
    ):
        if direction == "상승":
            return (
                f"{event_text} 시점과 온도 상승이 겹쳐 "
                "가전 발열 영향이 우선 검토할 원인 후보입니다."
            )
        return (
            f"{event_text} 시점과 온도 변화가 겹쳐 "
            "가전 동작 또는 주변 환경 변화가 우선 검토할 원인 후보입니다."
        )
    if "조리" in event_text or "열원" in event_text or "cooking" in lower_event:
        if direction == "상승":
            return (
                f"{event_text} 시점과 온도 상승이 겹쳐 "
                "조리 또는 열원 영향이 우선 검토할 원인 후보입니다."
            )
        return f"{event_text} 시점과 온도 변화가 겹쳐 열원 사용 여부가 우선 검토할 원인 후보입니다."
    if "센서" in event_text or "sensor" in lower_event:
        return (
            f"{event_text} 시점과 온도 변화가 겹쳐 "
            "센서 위치나 측정 조건 변화가 우선 검토할 원인 후보입니다."
        )
    if (
        "귀가" in event_text
        or "재실" in event_text
        or "외출" in event_text
        or "부재" in event_text
        or "occupancy" in lower_event
    ):
        return (
            f"{event_text} 시점과 온도 변화가 겹쳐 "
            "재실 상태 변화에 따른 문 개폐나 설비 사용 변화가 우선 검토할 원인 후보입니다."
        )
    return (
        f"{event_text} 시점과 온도 변화가 겹쳐 "
        "해당 입력 이벤트 영향이 우선 검토할 원인 후보입니다."
    )


def _expected_range(context: dict[str, Any]) -> dict[str, float] | None:
    raw = context.get("expected_range")
    if not isinstance(raw, dict):
        return None
    low = _round_float(raw.get("low"))
    median = _round_float(raw.get("median"))
    high = _round_float(raw.get("high"))
    if low is None or median is None or high is None:
        return None
    return {"low_c": low, "median_c": median, "high_c": high}


def _observed_timestamp(context: dict[str, Any]) -> str | None:
    raw = context.get("observed")
    if not isinstance(raw, dict):
        return None
    timestamp = raw.get("timestamp")
    return timestamp if isinstance(timestamp, str) and timestamp else None


def _observed_direction(context: dict[str, Any]) -> str | None:
    raw = context.get("observed")
    if not isinstance(raw, dict):
        return None
    direction = str(raw.get("direction") or "").lower()
    if direction in {"drop", "rise", "outlier"}:
        return direction
    return None


def _context_event_label(event_type: Any) -> str:
    text = str(event_type or "").strip()
    if not text or text == "context_event":
        return ""
    return {
        "aircon_on": "에어컨 가동",
        "ac_on": "에어컨 가동",
        "appliance_heat": "가전 동작 또는 발열",
        "cooking_heat": "조리 또는 열원 사용",
        "cooling_off": "에어컨 냉방 종료",
        "cooling_on": "에어컨 냉방 시작",
        "door_closed": "현관 또는 방문 닫힘",
        "door_open": "현관 또는 방문 열림",
        "heating_off": "난방 종료",
        "heating_on": "난방 시작",
        "hvac_on": "HVAC 가동",
        "occupancy_enter": "귀가 또는 재실 시작",
        "occupancy_leave": "외출 또는 부재 시작",
        "refrigerator_event": "냉장고 이벤트",
        "sensor_check": "온도 센서 점검",
        "sensor_moved": "온도 센서 위치 변경",
        "window_open": "거실 창문 열림",
        "window_closed": "거실 창문 닫힘",
    }.get(text, text)


def _context_event_name(event: dict[str, Any]) -> str:
    explicit = str(event.get("event") or "").strip()
    if explicit:
        return explicit
    label = str(event.get("label") or _context_event_label(event.get("type"))).strip()
    description = str(event.get("description") or "").strip()
    if description and label and label in description:
        return description
    if description and description not in label:
        return f"{label} {description}".strip()
    return label


def _context_event_text(event: dict[str, Any]) -> str:
    timestamp = str(event.get("timestamp") or "")
    event_text = _context_event_name(event)
    time = _short_timestamp_time(timestamp)
    return " · ".join(part for part in ["입력 이벤트", time, event_text] if part).strip()


def _short_timestamp_time(timestamp: str) -> str:
    return timestamp.split("T", 1)[1][:5] if "T" in timestamp else timestamp


def _parse_prompt_datetime(value: Any) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is not None:
        return parsed.astimezone(timezone.utc).replace(tzinfo=None)
    return parsed


def _format_korean_timestamp(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return text
    pieces = [f"{parsed.year:04d}년 {parsed.month:02d}월 {parsed.day:02d}일 {parsed.hour:02d}시"]
    if parsed.minute:
        pieces.append(f"{parsed.minute:02d}분")
    if parsed.second:
        pieces.append(f"{parsed.second:02d}초")
    return " ".join(pieces)


def _format_band(low: Any, high: Any) -> str:
    low_number = _float_or_none(low)
    high_number = _float_or_none(high)
    if low_number is None or high_number is None:
        return "없음"
    return f"{low_number:.1f}~{high_number:.1f} °C"


def _format_celsius(value: Any) -> str:
    number = _float_or_none(value)
    return "없음" if number is None else f"{number:.1f} °C"


def _format_celsius_range(low: Any, high: Any, *, fallback: Any = None) -> str:
    low_number = _float_or_none(low)
    high_number = _float_or_none(high)
    if low_number is None or high_number is None:
        return _format_celsius(fallback)
    if abs(low_number - high_number) < 1e-9:
        return f"{low_number:.1f} °C"
    return f"{low_number:.1f}~{high_number:.1f} °C"


def _format_temperature_deviation(value: Any, direction: Any) -> str:
    number = _float_or_none(value)
    if number is None:
        return "없음"
    label = {
        "drop": "낮음",
        "rise": "높음",
    }.get(str(direction or ""), "벗어남")
    return f"{number:.1f} °C {label}"


def _direction_label(direction: str) -> str:
    return {
        "drop": "하락",
        "rise": "상승",
        "mixed": "혼합",
        "outlier": "이탈",
    }.get(direction, direction)


def _quantile_label(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return "quantile"
    return text if text.lower().startswith("q") else f"q{text}"


def _quantile_number(value: Any) -> float | None:
    text = str(value or "").strip().lower()
    for prefix in ("q", "quantile_"):
        if text.startswith(prefix):
            text = text[len(prefix) :]
    try:
        number = float(text)
    except ValueError:
        return None
    return number if 0 < number < 1 else None


def _prediction_interval_label(
    low_value: Any,
    high_value: Any,
    *,
    include_quantiles: bool = False,
    basis_label: str = "정상 context 구간",
) -> str:
    quantile_label = f"{_quantile_label(low_value)}~{_quantile_label(high_value)}"
    low = _quantile_number(low_value)
    high = _quantile_number(high_value)
    if low is None or high is None or high <= low:
        return f"{quantile_label} {basis_label}"
    percent = (high - low) * 100
    rounded = round(percent)
    percent_text = (
        str(rounded)
        if abs(percent - rounded) < 0.05
        else f"{percent:.1f}".rstrip("0").rstrip(".")
    )
    label = f"{percent_text}% {basis_label}"
    return f"{label}({quantile_label})" if include_quantiles else label


def _round_float(value: Any, *, digits: int = 2) -> float | None:
    number = _float_or_none(value)
    return None if number is None else round(number, digits)


def _int_or_none(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _float_or_none(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number
