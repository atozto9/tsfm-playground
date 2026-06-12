"""Prompt construction for LLM explanations of deterministic power-tariff facts."""

from __future__ import annotations

from typing import Any

from .power_tariff import calculate_residential_bill, format_krw, format_kwh_label, round_kwh

_SCHEMA_VERSION = "power_tax_llm_prompt.v5"
_CHARGE_LABEL_WHITELIST = [
    "기본요금",
    "전력량요금",
    "기후환경요금",
    "연료비조정요금",
    "부가가치세",
    "전력산업기반기금",
]
_COPY_VERBATIM_FIELDS = [
    "billing_month",
    "billing_current_date",
    "contract",
    "season",
    "current_cumulative",
    "forecast_added_until_month_end",
    "projected_month_total",
    "active_tier",
    "estimated_bill",
    "savings_tip",
    "risk_message",
]
_MUST_NOT_INCLUDE = [
    "계산되지 않은 할인",
    "법적/공식 청구액 단정",
    "JSON에 없는 요금 단가",
    "JSON에 없는 요금 항목",
    "component_label_whitelist에 없는 요금 구성명",
    "마크다운",
]


def format_billing_current_date(period: dict[str, Any]) -> str:
    year = period.get("year")
    month = period.get("month")
    current_day = period.get("current_day")
    if isinstance(year, int) and isinstance(month, int) and isinstance(current_day, int):
        return f"{year}년 {month}월 {current_day}일 현재"
    if isinstance(year, int) and isinstance(month, int):
        return f"{year}년 {month}월 현재"
    return "현재"


def build_power_llm_prompt(
    *,
    usage: dict[str, Any],
    bill: dict[str, Any],
    period: dict[str, Any],
    risk_flags: list[str],
    status: str,
    risk_text: str,
) -> dict[str, Any]:
    observed_kwh = round_kwh(usage["observed_kwh"])
    forecast_to_month_end_kwh = round_kwh(
        usage["forecast_covered_kwh"] + usage["extrapolated_kwh"]
    )
    projected_month_kwh = round_kwh(usage["projected_month_kwh"])
    billing_window = period.get("billing_window", {})
    billing_month = {
        "label": f"{period['year']}년 {period['month']}월",
        "current_date": format_billing_current_date(period),
        "contract": bill["contract"]["label"],
        "season": bill["season"]["label"],
        "observed_days": billing_window.get("observed_days"),
        "remaining_days": usage["remaining_days"],
    }
    if billing_window.get("start_timestamp"):
        billing_month["observation_start"] = billing_window["start_timestamp"]
    if billing_window.get("end_timestamp"):
        billing_month["observation_end"] = billing_window["end_timestamp"]
    exact_values = {
        "billing_month": billing_month["label"],
        "billing_current_date": billing_month["current_date"],
        "contract": billing_month["contract"],
        "season": billing_month["season"],
        "observed_days": f"{billing_month['observed_days']}일",
        "remaining_days": f"{billing_month['remaining_days']}일",
        "current_cumulative": f"{observed_kwh} kWh",
        "forecast_added_until_month_end": f"{forecast_to_month_end_kwh} kWh",
        "projected_month_total": f"{projected_month_kwh} kWh",
        "active_tier": bill["active_tier"],
        "estimated_bill": f"{format_krw(bill['estimated_bill_krw'])} 원",
        "risk_message": risk_text,
    }
    savings_recommendation = _savings_recommendation(
        projected_month_kwh=projected_month_kwh,
        remaining_month_kwh=forecast_to_month_end_kwh,
        bill=bill,
        period=period,
    )
    exact_values["savings_tip"] = savings_recommendation["tip"]
    components = _bill_components(bill)
    facts = {
        "scenario": "monthly_power_bill_forecast",
        "response_mode": {
            "language": "ko",
            "audience": "demo_operator",
            "format": "plain_text",
            "length": "2~3 sentences",
        },
        "exact_output_values": exact_values,
        "copy_verbatim_contract": {
            "source": "facts.exact_output_values",
            "fields": _COPY_VERBATIM_FIELDS,
            "rule": (
                "kWh, 원, 월/날짜, 계약/계절/구간/리스크 문구는 "
                "이 필드의 문자열을 그대로 복사한다."
            ),
        },
        "billing_month": billing_month,
        "monthly_usage_kwh": {
            "current_cumulative": observed_kwh,
            "forecast_added_until_month_end": forecast_to_month_end_kwh,
            "projected_month_total": projected_month_kwh,
            "formula": (
                f"현재 누적 {observed_kwh}kWh + 월말까지 예측 "
                f"{forecast_to_month_end_kwh}kWh = 월말 예측 {projected_month_kwh}kWh"
            ),
        },
        "progressive_tariff": {
            "active_tier": bill["active_tier"],
            "basis": f"월말 예측 {projected_month_kwh}kWh 기준",
            "tier_guide": _compact_tier_guide(bill),
            "next_tier": _compact_next_tier(bill["next_tier"]),
        },
        "estimated_bill_krw": {
            "total": bill["estimated_bill_krw"],
            "components": components,
            "component_label_whitelist": _CHARGE_LABEL_WHITELIST,
            "component_label_rule": "요금 구성명을 언급할 때는 whitelist label만 그대로 사용한다.",
            "note": "데모용 예측 계산값이며 실제 청구액으로 단정하지 않는다.",
        },
        "risk": {
            "level": status,
            "flags": risk_flags,
            "message_hint": risk_text,
        },
        "savings_recommendation": savings_recommendation,
        "evidence_summary": _evidence_summary(
            exact_values=exact_values,
            billing_month=billing_month,
            projected_month_kwh=projected_month_kwh,
            bill=bill,
            components=components,
            savings_recommendation=savings_recommendation,
        ),
        "decision_boundary": _decision_boundary(),
        "operator_next_steps": _operator_next_steps(bill, risk_text),
        "small_llm_guidance": _small_llm_guidance(exact_values),
        "reasoning_guardrails": [
            (
                "전기요금 숫자는 estimated_bill_krw.total과 "
                "exact_output_values.estimated_bill만 사용한다."
            ),
            (
                "절감 권고 숫자는 savings_recommendation과 "
                "exact_output_values.savings_tip에 있는 값만 사용한다."
            ),
            "요금 항목명은 component_label_whitelist에 있는 표현만 쓴다.",
            "할인, 실청구액, 공식 고지, payload에 없는 단가/세부 항목을 만들지 않는다.",
            (
                "forecast_added_until_month_end는 예측 구간 합계이고, "
                "실제 요금은 projected_month_total 기준 계산값이다."
            ),
            (
                "5% 절감 시나리오는 이미 사용한 current_cumulative가 아니라 "
                "남은 기간 forecast_added_until_month_end에만 적용한다."
            ),
        ],
    }
    return {
        "schema_version": _SCHEMA_VERSION,
        "system": (
            "You write concise Korean energy-bill explanations. Use only the facts in the "
            "JSON payload. Do not recalculate tariff rates, invent discounts, or mention "
            "fields that are not in the payload. Copy exact_output_values verbatim when "
            "writing numbers, dates, tariff tiers, bill totals, and risk messages. Do not "
            "rename bill components."
        ),
        "user": {
            "instruction": (
                "월 단위 전기요금 예측 결과를 2~3문장으로 설명하라. "
                "1문장은 현재 누적 전력 사용량과 월말 예측 전력 사용량, "
                "1문장은 누진 구간과 예상 요금, "
                "마지막에는 savings_recommendation.tip의 절감 권고를 포함하라. "
                "숫자, 원/kWh, 날짜, 월, 구간, 리스크 문구는 exact_output_values에 있는 "
                "문자열을 그대로 복사하라."
            ),
            "facts": facts,
            "output_contract": {
                "language": "ko",
                "tone": "demo_operator_brief",
                "must_copy_exact_values": _COPY_VERBATIM_FIELDS,
                "sentence_plan": [
                    "현재 누적 전력 사용량과 월말 예측 전력 사용량을 설명한다.",
                    "적용 누진 구간과 예상 전기요금을 설명한다.",
                    "savings_recommendation.tip 절감 권고를 설명한다.",
                ],
                "must_include": [
                    "기준 날짜",
                    "현재 누적 전력 사용량",
                    "월말 예측 전력 사용량",
                    "적용 누진 구간",
                    "예상 전기요금",
                    "절감 권고",
                ],
                "charge_label_whitelist": _CHARGE_LABEL_WHITELIST,
                "charge_label_rule": "요금 구성명을 언급할 때는 위 목록의 표현만 그대로 사용한다.",
                "must_not_include": _MUST_NOT_INCLUDE,
            },
        },
    }


def _bill_components(bill: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {"label": "기본요금", "amount_krw": bill["basic_charge_krw"]},
        {"label": "전력량요금", "amount_krw": bill["energy_charge_krw"]},
        {"label": "기후환경요금", "amount_krw": bill["climate_charge_krw"]},
        {"label": "연료비조정요금", "amount_krw": bill["fuel_adjustment_charge_krw"]},
        {"label": "부가가치세", "amount_krw": bill["vat_krw"]},
        {"label": "전력산업기반기금", "amount_krw": bill["power_industry_fund_krw"]},
    ]


def _evidence_summary(
    *,
    exact_values: dict[str, str],
    billing_month: dict[str, Any],
    projected_month_kwh: float,
    bill: dict[str, Any],
    components: list[dict[str, Any]],
    savings_recommendation: dict[str, Any],
) -> list[dict[str, Any]]:
    return [
        {
            "type": "billing_window",
            "summary": (
                f"{exact_values['billing_current_date']} · "
                f"{exact_values['billing_month']} {exact_values['contract']} "
                f"{exact_values['season']}, 관측 {exact_values['observed_days']} "
                f"+ 잔여 {exact_values['remaining_days']}"
            ),
            "allowed_use": "월 단위 계산 범위 설명",
            "source_fields": ["billing_month", "exact_output_values"],
        },
        {
            "type": "usage_projection",
            "summary": (
                f"{exact_values['current_cumulative']} + "
                f"{exact_values['forecast_added_until_month_end']} = "
                f"{exact_values['projected_month_total']}"
            ),
            "allowed_use": "사용량 예측 근거 설명",
            "source_fields": ["monthly_usage_kwh", "exact_output_values"],
        },
        {
            "type": "tariff_application",
            "summary": (
                f"월말 예측 {projected_month_kwh} kWh 기준 "
                f"{exact_values['active_tier']} 적용"
            ),
            "allowed_use": "누진 구간 설명",
            "source_fields": ["progressive_tariff", "exact_output_values"],
        },
        {
            "type": "bill_total",
            "summary": f"예상 전기요금 {exact_values['estimated_bill']}",
            "allowed_use": "계산된 예상 요금 설명",
            "source_fields": ["estimated_bill_krw.total", "exact_output_values"],
        },
        {
            "type": "bill_components",
            "summary": ", ".join(
                f"{component['label']} {format_krw(component['amount_krw'])}원"
                for component in components
            ),
            "allowed_use": "요금 구성 설명이 필요할 때만 사용",
            "source_fields": ["estimated_bill_krw.components"],
        },
        {
            "type": "risk",
            "summary": exact_values["risk_message"],
            "allowed_use": "절감 포인트 또는 누진 리스크 설명",
            "source_fields": ["risk.message_hint", "exact_output_values"],
        },
        {
            "type": "savings_recommendation",
            "summary": savings_recommendation["tip"],
            "allowed_use": "절감 권고 설명",
            "source_fields": ["savings_recommendation", "exact_output_values.savings_tip"],
        },
    ]


def _decision_boundary() -> dict[str, Any]:
    return {
        "observed_facts": [
            "billing_month.observed_days와 current_cumulative는 입력 전력 시계열의 월 누적값이다.",
        ],
        "model_inference": [
            "forecast_added_until_month_end와 projected_month_total은 forecast 기반 예측값이다.",
        ],
        "deterministic_calculation": [
            (
                "active_tier와 estimated_bill은 tariff calculator가 "
                "projected_month_total에 적용한 결과다."
            ),
            "estimated_bill_krw.components는 계산된 요금 구성값이며 항목명은 whitelist만 허용된다.",
        ],
        "not_allowed_claims": [
            "실제 청구액 또는 공식 고지액 단정",
            "계산되지 않은 할인/복지/계약 변경",
            "payload에 없는 요금 단가 또는 요금 항목명",
            "component_label_whitelist에 없는 요금 구성명",
        ],
    }


def _operator_next_steps(bill: dict[str, Any], risk_text: str) -> list[dict[str, str]]:
    next_tier = bill.get("next_tier")
    steps = [{"label": "월말 예측 확인", "description": risk_text}]
    if next_tier:
        steps.append(
            {
                "label": "다음 구간 여유 확인",
                "description": (
                    f"{next_tier['tier']}까지 {round_kwh(next_tier['remaining_kwh'])} kWh 남음"
                ),
            }
        )
    steps.append(
        {
            "label": "피크 사용 조정",
            "description": (
                "월말까지 고사용 시간대 부하를 줄이면 "
                "다음 누진 구간 진입 리스크를 낮출 수 있다."
            ),
        }
    )
    return steps[:3]


def _savings_recommendation(
    *,
    projected_month_kwh: float,
    remaining_month_kwh: float,
    bill: dict[str, Any],
    period: dict[str, Any],
) -> dict[str, Any]:
    reduction_rate = 0.05
    current_bill_krw = int(bill["estimated_bill_krw"])
    reduction_kwh = round_kwh(max(0.0, remaining_month_kwh * reduction_rate))
    reduced_projected_kwh = round_kwh(max(0.0, projected_month_kwh - reduction_kwh))
    reduced_remaining_month_kwh = round_kwh(
        max(0.0, remaining_month_kwh - reduction_kwh)
    )
    reduced_bill = calculate_residential_bill(
        reduced_projected_kwh,
        _tariff_options_for_recalculation(bill, period),
    )
    reduced_bill_krw = int(reduced_bill["estimated_bill_krw"])
    savings_krw = max(0, current_bill_krw - reduced_bill_krw)
    savings_percent = (
        round((savings_krw / current_bill_krw) * 100.0, 1) if current_bill_krw else 0.0
    )
    tier_change = (
        "same_tier"
        if reduced_bill["active_tier"] == bill["active_tier"]
        else "lower_tier"
    )
    if savings_krw > 0:
        tip = (
            "절감 권고: 남은 기간 예상 사용량을 "
            f"5%({format_kwh_label(reduction_kwh)} kWh) 줄이는 시나리오에서는 "
            f"예상 요금이 {format_krw(current_bill_krw)} 원에서 "
            f"{format_krw(reduced_bill_krw)} 원으로 약 {savings_percent}% 낮아질 수 있습니다."
        )
    else:
        tip = (
            "절감 권고: 남은 기간 예상 사용량을 5% 줄이는 시나리오에서도 "
            "계산상 예상 요금 절감 폭은 제한적입니다."
        )
    if tier_change == "lower_tier":
        tip = (
            f"{tip} 누진 구간은 {bill['active_tier']}에서 "
            f"{reduced_bill['active_tier']}로 낮아집니다."
        )
    else:
        tip = f"{tip} 누진 구간은 {bill['active_tier']}로 유지됩니다."
    return {
        "scenario": "reduce_remaining_month_usage_by_5_percent",
        "reduction_scope": "remaining_month_usage",
        "basis": "remaining_month_usage_only_same_tariff_options_as_estimated_bill",
        "reduction_percent": reduction_rate * 100.0,
        "remaining_month_usage_before_reduction_kwh": remaining_month_kwh,
        "usage_reduction_kwh": reduction_kwh,
        "remaining_month_usage_after_reduction_kwh": reduced_remaining_month_kwh,
        "projected_month_total_after_reduction_kwh": reduced_projected_kwh,
        "estimated_bill_before_reduction_krw": current_bill_krw,
        "estimated_bill_after_reduction_krw": reduced_bill_krw,
        "estimated_bill_savings_krw": savings_krw,
        "estimated_bill_savings_percent": savings_percent,
        "tier_before_reduction": bill["active_tier"],
        "tier_after_reduction": reduced_bill["active_tier"],
        "tier_change": tier_change,
        "tip": tip,
    }


def _tariff_options_for_recalculation(
    bill: dict[str, Any],
    period: dict[str, Any],
) -> dict[str, Any]:
    rates = bill.get("rates", {})
    return {
        "voltage": bill["contract"]["voltage"],
        "year": period["year"],
        "month": period["month"],
        "climate_rate_krw_per_kwh": rates.get("climate_rate_krw_per_kwh", 9.0),
        "fuel_adjustment_rate_krw_per_kwh": rates.get("fuel_adjustment_rate_krw_per_kwh", 5.0),
        "discount_krw": bill.get("discount_krw", 0),
        "vat_rate": rates.get("vat_rate", 0.10),
        "power_industry_fund_rate": rates.get("power_industry_fund_rate", 0.027),
    }


def _small_llm_guidance(exact_values: dict[str, str]) -> dict[str, Any]:
    return {
        "copy_verbatim_from": "facts.exact_output_values",
        "copy_verbatim_fields": _COPY_VERBATIM_FIELDS,
        "write_order": [
            {
                "sentence": 1,
                "use_exact_fields": [
                    "billing_current_date",
                    "current_cumulative",
                    "projected_month_total",
                ],
                "purpose": "현재 누적 전력 사용량과 월말 예측 전력 사용량 설명",
            },
            {
                "sentence": 2,
                "use_exact_fields": ["active_tier", "estimated_bill"],
                "purpose": "누진 구간과 예상 요금 설명",
            },
            {
                "sentence": 3,
                "use_exact_fields": ["savings_tip"],
                "purpose": "계산된 절감 권고 설명",
            },
        ],
        "response_template": (
            f"{exact_values['billing_current_date']} 누적 전력 사용량은 "
            f"{exact_values['current_cumulative']}이며 월말 예측 전력 사용량은 "
            f"{exact_values['projected_month_total']}입니다. 적용 누진 구간은 "
            f"{exact_values['active_tier']}이며 예상 전기요금은 "
            f"{exact_values['estimated_bill']}입니다. {exact_values['savings_tip']}"
        ),
        "validation_checklist": [
            "kWh와 원 금액은 exact_output_values 문자열과 일치해야 한다.",
            "요금 항목명은 charge_label_whitelist에 있는 표현만 써야 한다.",
            "실제 청구액, 할인, payload에 없는 단가를 언급하지 않아야 한다.",
        ],
    }


def _format_tier_range(tier: dict[str, Any]) -> str:
    upper = tier.get("to_kwh")
    if upper is None:
        return f"{format_kwh_label(tier['from_kwh'])}kWh 초과"
    return f"{format_kwh_label(tier['from_kwh'])}~{format_kwh_label(upper)}kWh"


def _compact_next_tier(next_tier: dict[str, Any] | None) -> dict[str, Any] | None:
    if not next_tier:
        return None
    return {
        "tier": next_tier["tier"],
        "threshold_kwh": round_kwh(next_tier["threshold_kwh"]),
        "remaining_kwh": round_kwh(next_tier["remaining_kwh"]),
    }


def _compact_tier_guide(bill: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "tier": tier["tier"],
            "range": _format_tier_range(tier),
            "is_active": tier["tier"] == bill["active_tier"],
        }
        for tier in bill["tier_schedule"]
    ]
