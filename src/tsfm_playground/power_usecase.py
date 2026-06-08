"""Power-tax forecasting usecase assembly."""

from __future__ import annotations

from .power_prompt import build_power_llm_prompt, format_billing_current_date
from .power_tariff import (
    TARIFF_SOURCE_VERSION,
    billing_series_for_tariff,
    calculate_residential_bill,
    format_krw,
    power_risk_flags,
    power_status,
    project_month_usage,
    resolve_tariff_options,
)
from .schemas import ForecastResponse, UsecaseEvent, UsecaseMetric, UsecaseRequest, UsecaseResponse


def run_power_tax(
    req: UsecaseRequest,
    forecast: ForecastResponse,
    *,
    usecase_id: str,
    title: str,
) -> UsecaseResponse:
    series = req.series[0]
    forecast_series = forecast.forecasts[0]
    tariff_options = resolve_tariff_options(req, series)
    billing_series, billing_options, billing_window = billing_series_for_tariff(
        series,
        tariff_options,
    )
    usage = project_month_usage(billing_series, forecast_series.point, billing_options)
    bill = calculate_residential_bill(usage["projected_month_kwh"], billing_options)
    period = {
        "year": billing_options["year"],
        "month": billing_options["month"],
        "days_in_month": billing_options["days_in_month"],
        "current_day": billing_options["current_day"],
        "remaining_days": usage["remaining_days"],
        "season": bill["season"],
        "billing_window": billing_window,
    }
    risk_flags = power_risk_flags(usage, bill)
    tier = str(bill["active_tier"])
    status = power_status(tier, bill.get("next_tier"))
    risk_text = _power_risk_text(tier, bill.get("next_tier"))
    status_reason = _power_status_reason(tier, bill.get("next_tier"))

    billing_current_date = format_billing_current_date(period)
    description = (
        f"{billing_current_date} 누적 사용량은 {usage['observed_kwh']:.1f}kWh이고, 월말 예측치는 "
        f"{usage['projected_month_kwh']:.1f}kWh입니다. 적용 구간은 {tier}이며 "
        f"예상 전기요금은 약 {format_krw(bill['estimated_bill_krw'])}원입니다. {risk_text}"
    )
    llm_prompt = build_power_llm_prompt(
        usage=usage,
        bill=bill,
        period=period,
        risk_flags=risk_flags,
        status=status,
        risk_text=risk_text,
    )

    return UsecaseResponse(
        usecase_id=usecase_id,
        title=title,
        kind="forecasting",
        status=status,
        label=tier,
        confidence=None,
        text_description=description,
        metrics=[
            _metric(
                "observed_month_kwh",
                "현재 누적 사용량",
                f"{usage['observed_kwh']:.1f}",
                unit="kWh",
            ),
            _metric(
                "projected_month_kwh",
                "월말 예측 사용량",
                f"{usage['projected_month_kwh']:.1f}",
                unit="kWh",
                status=status,
                status_reason=status_reason,
            ),
            _metric(
                "estimated_bill",
                "예상 전기요금",
                format_krw(bill["estimated_bill_krw"]),
                unit="원",
                status=status,
                status_reason=status_reason,
            ),
            _metric(
                "progressive_tier",
                "누진 구간",
                tier,
                status=status,
                status_reason=status_reason,
            ),
        ],
        events=[
            UsecaseEvent(
                index=len(series.values) + len(forecast_series.point) - 1,
                label="projected_tier",
                severity=status,
                value=usage["projected_month_kwh"],
                description=risk_text,
                severity_reason=status_reason,
            )
        ],
        input_echo=forecast.input_echo,
        forecast=forecast,
        raw={
            "tariff_policy": TARIFF_SOURCE_VERSION,
            "period": period,
            "billing_window": billing_window,
            "usage": usage,
            "bill": bill,
            "risk_flags": risk_flags,
            "status_reason": status_reason,
            "llm_prompt": llm_prompt,
        },
    )


def _metric(
    key: str,
    label: str,
    value: str,
    *,
    unit: str | None = None,
    status: str = "info",
    status_reason: str | None = None,
) -> UsecaseMetric:
    return UsecaseMetric(
        key=key,
        label=label,
        value=value,
        unit=unit,
        status=status,
        status_reason=status_reason,
    )


def _power_status_reason(tier: str, next_tier: dict | None) -> str:
    if tier in {"3단계", "슈퍼유저"}:
        return f"월말 예측 사용량이 {tier} 누진 구간에 들어가 위험으로 표시합니다."
    if next_tier and next_tier["remaining_kwh"] <= 20:
        return (
            f"{next_tier['tier']} 진입까지 {next_tier['remaining_kwh']:.1f}kWh만 남아 "
            "주의로 표시합니다."
        )
    if tier == "2단계":
        return "월말 예측 사용량이 2단계 누진 구간에 들어가 주의로 표시합니다."
    return "월말 예측 사용량이 1단계 누진 구간 안에 있어 정상으로 표시합니다."


def _power_risk_text(tier: str, next_tier: dict | None) -> str:
    if tier in {"3단계", "슈퍼유저"}:
        return "고위험 누진 구간에 들어간 것으로 계산됩니다."
    if next_tier and next_tier["remaining_kwh"] <= 20:
        return f"{next_tier['tier']}까지 약 {next_tier['remaining_kwh']:.1f}kWh 남아 있습니다."
    if tier == "2단계":
        return "2단계 누진 구간에 진입했지만 3단계까지는 여유가 있습니다."
    return "현재 예측 범위에서는 낮은 누진 구간을 유지할 가능성이 큽니다."
