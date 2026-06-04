"""Prompt construction for LLM explanations of deterministic power-tariff facts."""

from __future__ import annotations

from typing import Any

from .power_tariff import format_krw, format_kwh_label, round_kwh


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
        "current_cumulative": f"{observed_kwh} kWh",
        "forecast_added_until_month_end": f"{forecast_to_month_end_kwh} kWh",
        "projected_month_total": f"{projected_month_kwh} kWh",
        "active_tier": bill["active_tier"],
        "estimated_bill": f"{format_krw(bill['estimated_bill_krw'])} 원",
    }
    facts = {
        "scenario": "monthly_power_bill_forecast",
        "exact_output_values": exact_values,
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
            "components": [
                {"label": "기본요금", "amount_krw": bill["basic_charge_krw"]},
                {"label": "전력량요금", "amount_krw": bill["energy_charge_krw"]},
                {"label": "기후환경요금", "amount_krw": bill["climate_charge_krw"]},
                {"label": "연료비조정요금", "amount_krw": bill["fuel_adjustment_charge_krw"]},
                {"label": "부가가치세", "amount_krw": bill["vat_krw"]},
                {"label": "전력산업기반기금", "amount_krw": bill["power_industry_fund_krw"]},
            ],
            "note": "데모용 예측 계산값이며 실제 청구액으로 단정하지 않는다.",
        },
        "risk": {
            "level": status,
            "flags": risk_flags,
            "message_hint": risk_text,
        },
    }
    return {
        "schema_version": "power_tax_llm_prompt.v2",
        "system": (
            "You write concise Korean energy-bill explanations. Use only the facts in the "
            "JSON payload. Do not recalculate tariff rates, invent discounts, or mention "
            "fields that are not in the payload. Copy exact_output_values verbatim when "
            "writing numbers."
        ),
        "user": {
            "instruction": (
                "월 단위 전기요금 예측 결과를 2~3문장으로 설명하라. "
                "1문장은 현재 누적과 월말 예측, 1문장은 누진 구간과 예상 요금, "
                "마지막에는 사용자가 바로 이해할 수 있는 절감 포인트 1개를 포함하라. "
                "숫자와 원/kWh 값은 exact_output_values에 있는 문자열을 그대로 복사하라."
            ),
            "facts": facts,
            "output_contract": {
                "language": "ko",
                "tone": "demo_operator_brief",
                "must_include": [
                    "현재 누적 kWh",
                    "월말 예측 kWh",
                    "적용 누진 구간",
                    "예상 전기요금",
                ],
                "charge_label_whitelist": [
                    "기본요금",
                    "전력량요금",
                    "기후환경요금",
                    "연료비조정요금",
                    "부가가치세",
                    "전력산업기반기금",
                ],
                "charge_label_rule": "요금 구성명을 언급할 때는 위 목록의 표현만 그대로 사용한다.",
                "must_not_include": [
                    "계산되지 않은 할인",
                    "법적/공식 청구액 단정",
                    "JSON에 없는 요금 단가",
                    "마크다운",
                ],
            },
        },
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
