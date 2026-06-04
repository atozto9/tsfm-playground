"""Deterministic demo usecase orchestration for classification/forecast/anomaly flows."""

from __future__ import annotations

import calendar
import math
import statistics
from typing import Any

from .forecast import build_input_echo
from .schemas import (
    ForecastRequest,
    ForecastResponse,
    TimeSeriesIn,
    UsecaseEvent,
    UsecaseInfo,
    UsecaseMetric,
    UsecaseRequest,
    UsecaseResponse,
)

USECASES = [
    UsecaseInfo(
        id="occupancy_classification",
        title="재실/비재실 판단",
        kind="classification",
        summary="전력, CO2, Wi-Fi activity 신호로 현재 공간 점유 상태를 분류합니다.",
        required_series=["plug_load", "co2_ppm", "wifi_clients"],
        text_description=(
            "classification 모델 슬롯입니다. 데모에서는 최근 구간의 전력/CO2/네트워크 "
            "활동 수준을 결합해 재실 확률과 근거 설명을 만듭니다."
        ),
    ),
    UsecaseInfo(
        id="power_tax_forecast",
        title="전력 사용량 및 누진세 리스크",
        kind="forecasting",
        summary="전력 사용량을 예측하고 월 누적 사용량의 누진 구간 진입 가능성을 설명합니다.",
        required_series=["daily_kwh"],
        text_description=(
            "forecasting + text description 슬롯입니다. 예측값과 누진 구간 규칙을 먼저 "
            "계산한 뒤, LLM이 붙을 위치에 설명 문장을 생성합니다."
        ),
    ),
    UsecaseInfo(
        id="temperature_anomaly",
        title="이상온도 탐지",
        kind="anomaly",
        summary="온도 시계열에서 급격한 스파이크나 기준 분포 밖의 값을 탐지합니다.",
        required_series=["ambient_temperature"],
        text_description=(
            "anomaly 모델 슬롯입니다. 데모에서는 robust z-score와 변화량을 함께 보고 "
            "이상 포인트와 간단한 원인 후보 설명을 만듭니다."
        ),
    ),
]

USECASE_BY_ID = {item.id: item for item in USECASES}

TARIFF_SOURCE_VERSION = "kepco_residential_2025_07_demo"
TARIFF_SOURCES = [
    {
        "name": "KEPCO electricity bill calculator",
        "url": "https://home.kepco.co.kr/kepco/front/html/CY/J/A/CYJAPP010.html",
        "used_for": "bill calculation order and tax/fund rounding",
    },
    {
        "name": "KEEI/KESIS tariff table sourced from KEPCO",
        "url": "https://www.kesis.net/FileDownloadAction.do?file=%2Fadmin%2Fadmin_RegList.jsp%2F20240513%2F216001715577966591_01.pdf",
        "used_for": "residential low/high voltage tier rates; verify before production",
    },
]

RESIDENTIAL_TARIFFS: dict[str, dict[str, Any]] = {
    "low": {
        "label": "주택용 저압",
        "tiers": {
            "regular": [
                {
                    "name": "1단계",
                    "from_kwh": 0.0,
                    "to_kwh": 200.0,
                    "basic_krw": 910,
                    "rate_krw_per_kwh": 120.0,
                },
                {
                    "name": "2단계",
                    "from_kwh": 200.0,
                    "to_kwh": 400.0,
                    "basic_krw": 1600,
                    "rate_krw_per_kwh": 214.6,
                },
                {
                    "name": "3단계",
                    "from_kwh": 400.0,
                    "to_kwh": None,
                    "basic_krw": 7300,
                    "rate_krw_per_kwh": 307.3,
                },
            ],
            "summer": [
                {
                    "name": "1단계",
                    "from_kwh": 0.0,
                    "to_kwh": 300.0,
                    "basic_krw": 910,
                    "rate_krw_per_kwh": 120.0,
                },
                {
                    "name": "2단계",
                    "from_kwh": 300.0,
                    "to_kwh": 450.0,
                    "basic_krw": 1600,
                    "rate_krw_per_kwh": 214.6,
                },
                {
                    "name": "3단계",
                    "from_kwh": 450.0,
                    "to_kwh": None,
                    "basic_krw": 7300,
                    "rate_krw_per_kwh": 307.3,
                },
            ],
        },
        "superuser_rate_krw_per_kwh": 736.2,
    },
    "high": {
        "label": "주택용 고압",
        "tiers": {
            "regular": [
                {
                    "name": "1단계",
                    "from_kwh": 0.0,
                    "to_kwh": 200.0,
                    "basic_krw": 730,
                    "rate_krw_per_kwh": 105.0,
                },
                {
                    "name": "2단계",
                    "from_kwh": 200.0,
                    "to_kwh": 400.0,
                    "basic_krw": 1260,
                    "rate_krw_per_kwh": 174.0,
                },
                {
                    "name": "3단계",
                    "from_kwh": 400.0,
                    "to_kwh": None,
                    "basic_krw": 6060,
                    "rate_krw_per_kwh": 242.3,
                },
            ],
            "summer": [
                {
                    "name": "1단계",
                    "from_kwh": 0.0,
                    "to_kwh": 300.0,
                    "basic_krw": 730,
                    "rate_krw_per_kwh": 105.0,
                },
                {
                    "name": "2단계",
                    "from_kwh": 300.0,
                    "to_kwh": 450.0,
                    "basic_krw": 1260,
                    "rate_krw_per_kwh": 174.0,
                },
                {
                    "name": "3단계",
                    "from_kwh": 450.0,
                    "to_kwh": None,
                    "basic_krw": 6060,
                    "rate_krw_per_kwh": 242.3,
                },
            ],
        },
        "superuser_rate_krw_per_kwh": 601.3,
    },
}

SUPERUSER_MONTHS = {1, 2, 7, 8, 12}
SUPERUSER_THRESHOLD_KWH = 1000.0


def list_usecases() -> list[UsecaseInfo]:
    return list(USECASES)


def usecase_exists(usecase_id: str) -> bool:
    return usecase_id in USECASE_BY_ID


def forecast_request_for_usecase(req: UsecaseRequest, model_id: str | None) -> ForecastRequest:
    return ForecastRequest.model_validate(req.model_dump()).model_copy(
        update={"model_id": model_id},
    )


def run_usecase(
    usecase_id: str,
    req: UsecaseRequest,
    *,
    forecast: ForecastResponse | None = None,
) -> UsecaseResponse:
    if usecase_id == "occupancy_classification":
        return _run_occupancy(req)
    if usecase_id == "power_tax_forecast":
        if forecast is None:
            raise ValueError("power_tax_forecast requires a forecast response.")
        return _run_power_tax(req, forecast)
    if usecase_id == "temperature_anomaly":
        return _run_temperature_anomaly(req)
    raise KeyError(f"Unknown usecase_id {usecase_id!r}.")


def _echo(req: UsecaseRequest):
    forecast_req = ForecastRequest.model_validate(req.model_dump())
    return build_input_echo(forecast_req)


def _series_label(series: TimeSeriesIn, fallback: str) -> str:
    return series.name or series.id or fallback


def _matches(series: TimeSeriesIn, tokens: tuple[str, ...]) -> bool:
    name = f"{series.name or ''} {series.id or ''}".lower()
    return any(token in name for token in tokens)


def _series_by_tokens(req: UsecaseRequest, tokens: tuple[str, ...]) -> list[TimeSeriesIn]:
    matches = [series for series in req.series if _matches(series, tokens)]
    return matches or list(req.series)


def _recent_mean(values: list[float], window: int = 3) -> float:
    sample = values[-min(window, len(values)) :]
    return statistics.fmean(sample)


def _normalized_recent_level(values: list[float]) -> float:
    if not values:
        return 0.0
    low = min(values)
    high = max(values)
    if math.isclose(low, high):
        return 0.5
    return max(0.0, min(1.0, (_recent_mean(values) - low) / (high - low)))


def _metric(
    label: str,
    value: str,
    *,
    unit: str | None = None,
    status: str = "info",
) -> UsecaseMetric:
    return UsecaseMetric(label=label, value=value, unit=unit, status=status)


def _floor_to_tens(value: float) -> int:
    return int(math.floor(value / 10.0) * 10)


def _round_half_up(value: float) -> int:
    return int(math.floor(value + 0.5))


def _positive_values(values: list[float]) -> list[float]:
    return [max(0.0, float(value)) for value in values]


def _option_mapping(req: UsecaseRequest, key: str) -> dict[str, Any]:
    value = req.model_options.get(key, {})
    return value if isinstance(value, dict) else {}


def _float_option(options: dict[str, Any], key: str, default: float) -> float:
    value = options.get(key, default)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _int_option(
    options: dict[str, Any],
    key: str,
    default: int,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    value = options.get(key, default)
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = default
    if minimum is not None:
        number = max(minimum, number)
    if maximum is not None:
        number = min(maximum, number)
    return number


def _infer_period_from_timestamps(series: TimeSeriesIn) -> dict[str, int]:
    if not series.timestamps:
        return {}
    for timestamp in reversed(series.timestamps):
        try:
            year_raw, month_raw, day_raw = timestamp[:10].split("-")
            return {
                "year": int(year_raw),
                "month": int(month_raw),
                "current_day": int(day_raw),
            }
        except (TypeError, ValueError):
            continue
    return {}


def _tariff_options(req: UsecaseRequest, series: TimeSeriesIn) -> dict[str, Any]:
    raw = _option_mapping(req, "tariff")
    inferred = _infer_period_from_timestamps(series)
    voltage = str(raw.get("voltage", "low")).lower()
    if voltage not in RESIDENTIAL_TARIFFS:
        voltage = "low"
    month = _int_option(raw, "month", inferred.get("month", 6), minimum=1, maximum=12)
    year = _int_option(raw, "year", inferred.get("year", 2026), minimum=1)
    calendar_days = calendar.monthrange(year, month)[1]
    days_in_month = _int_option(
        raw,
        "days_in_month",
        calendar_days,
        minimum=1,
        maximum=calendar_days,
    )
    current_day = _int_option(
        raw,
        "current_day",
        inferred.get("current_day", len(series.values)),
        minimum=0,
        maximum=days_in_month,
    )
    default_fund_rate = _power_industry_fund_rate(year, month)
    return {
        "voltage": voltage,
        "year": year,
        "month": month,
        "days_in_month": days_in_month,
        "current_day": current_day,
        "climate_rate_krw_per_kwh": _float_option(raw, "climate_rate_krw_per_kwh", 9.0),
        "fuel_adjustment_rate_krw_per_kwh": _float_option(
            raw,
            "fuel_adjustment_rate_krw_per_kwh",
            5.0,
        ),
        "discount_krw": max(0.0, _float_option(raw, "discount_krw", 0.0)),
        "vat_rate": max(0.0, _float_option(raw, "vat_rate", 0.10)),
        "power_industry_fund_rate": max(
            0.0,
            _float_option(raw, "power_industry_fund_rate", default_fund_rate),
        ),
    }


def _power_industry_fund_rate(year: int, month: int) -> float:
    if (year, month) >= (2025, 7):
        return 0.027
    if (year, month) >= (2024, 7):
        return 0.032
    return 0.037


def _billing_series_for_tariff(
    series: TimeSeriesIn,
    options: dict[str, Any],
) -> tuple[TimeSeriesIn, dict[str, Any], dict[str, Any]]:
    values = list(series.values)
    current_day = int(options["current_day"])
    window_days = max(1, min(len(values), current_day if current_day > 0 else len(values)))
    start_index = len(values) - window_days
    timestamps = (
        series.timestamps[start_index:]
        if series.timestamps and len(series.timestamps) == len(values)
        else None
    )
    billing_options = {**options, "current_day": window_days}
    billing_series = TimeSeriesIn(
        id=series.id,
        name=series.name,
        values=values[start_index:],
        timestamps=timestamps,
    )
    return billing_series, billing_options, {
        "source_series_length": len(values),
        "start_index": start_index,
        "end_index": len(values),
        "observed_days": window_days,
        "configured_current_day": current_day,
        "start_timestamp": timestamps[0] if timestamps else None,
        "end_timestamp": timestamps[-1] if timestamps else None,
    }


def _season_key(month: int) -> str:
    return "summer" if month in {7, 8} else "regular"


def _season_label(month: int) -> str:
    if month in {7, 8}:
        return "하계"
    if month in {12, 1, 2}:
        return "동계"
    return "기타계절"


def _superuser_applies(month: int) -> bool:
    return month in SUPERUSER_MONTHS


def _tier_schedule(voltage: str, month: int) -> list[dict[str, Any]]:
    return list(RESIDENTIAL_TARIFFS[voltage]["tiers"][_season_key(month)])


def _active_tier(tiers: list[dict[str, Any]], projected_kwh: float, month: int) -> dict[str, Any]:
    if _superuser_applies(month) and projected_kwh > SUPERUSER_THRESHOLD_KWH:
        return {
            **tiers[-1],
            "name": "슈퍼유저",
            "from_kwh": SUPERUSER_THRESHOLD_KWH,
            "to_kwh": None,
        }
    for tier in tiers:
        upper = tier["to_kwh"]
        if upper is None or projected_kwh <= upper:
            return tier
    return tiers[-1]


def _tier_breakdown(
    tiers: list[dict[str, Any]],
    projected_kwh: float,
    *,
    month: int,
    superuser_rate: float,
) -> list[dict[str, Any]]:
    breakdown: list[dict[str, Any]] = []
    superuser_applies = _superuser_applies(month)
    for tier in tiers:
        lower = float(tier["from_kwh"])
        upper = tier["to_kwh"]
        if upper is None:
            upper = SUPERUSER_THRESHOLD_KWH if superuser_applies else projected_kwh
        segment_kwh = max(0.0, min(projected_kwh, float(upper)) - lower)
        if segment_kwh <= 0:
            continue
        rate = float(tier["rate_krw_per_kwh"])
        breakdown.append(
            {
                "tier": tier["name"],
                "from_kwh": lower,
                "to_kwh": float(upper),
                "kwh": round(segment_kwh, 4),
                "rate_krw_per_kwh": rate,
                "charge_krw": round(segment_kwh * rate, 4),
            }
        )
    if superuser_applies and projected_kwh > SUPERUSER_THRESHOLD_KWH:
        segment_kwh = projected_kwh - SUPERUSER_THRESHOLD_KWH
        breakdown.append(
            {
                "tier": "슈퍼유저",
                "from_kwh": SUPERUSER_THRESHOLD_KWH,
                "to_kwh": None,
                "kwh": round(segment_kwh, 4),
                "rate_krw_per_kwh": superuser_rate,
                "charge_krw": round(segment_kwh * superuser_rate, 4),
            }
        )
    return breakdown


def _tier_schedule_display(
    tiers: list[dict[str, Any]],
    *,
    month: int,
    superuser_rate: float,
) -> list[dict[str, Any]]:
    schedule = [
        {
            "tier": tier["name"],
            "from_kwh": tier["from_kwh"],
            "to_kwh": tier["to_kwh"],
            "basic_krw": tier["basic_krw"],
            "rate_krw_per_kwh": tier["rate_krw_per_kwh"],
        }
        for tier in tiers
    ]
    if _superuser_applies(month):
        schedule.append(
            {
                "tier": "슈퍼유저",
                "from_kwh": SUPERUSER_THRESHOLD_KWH,
                "to_kwh": None,
                "basic_krw": tiers[-1]["basic_krw"],
                "rate_krw_per_kwh": superuser_rate,
            }
        )
    return schedule


def _next_tier_context(
    tiers: list[dict[str, Any]],
    active_name: str,
    projected_kwh: float,
    month: int,
) -> dict[str, Any] | None:
    for index, tier in enumerate(tiers[:-1]):
        if active_name == tier["name"]:
            threshold = float(tier["to_kwh"])
            return {
                "tier": tiers[index + 1]["name"],
                "threshold_kwh": threshold,
                "remaining_kwh": round(max(0.0, threshold - projected_kwh), 4),
            }
    if active_name == tiers[-1]["name"] and _superuser_applies(month):
        return {
            "tier": "슈퍼유저",
            "threshold_kwh": SUPERUSER_THRESHOLD_KWH,
            "remaining_kwh": round(max(0.0, SUPERUSER_THRESHOLD_KWH - projected_kwh), 4),
        }
    return None


def _project_month_usage(
    series: TimeSeriesIn,
    forecast_points: list[float],
    options: dict[str, Any],
) -> dict[str, Any]:
    observed_values = _positive_values(series.values)
    forecast_values = _positive_values(forecast_points)
    observed_kwh = sum(observed_values)
    forecast_window_kwh = sum(forecast_values)
    days_in_month = int(options["days_in_month"])
    current_day = int(options["current_day"])
    remaining_days = max(0, days_in_month - current_day)
    covered_days = min(len(forecast_values), remaining_days)
    covered_kwh = sum(forecast_values[:covered_days])
    extrapolated_days = max(0, remaining_days - covered_days)
    fallback_daily_kwh = statistics.fmean(observed_values[-min(7, len(observed_values)) :])
    extrapolated_daily_kwh = (
        statistics.fmean(forecast_values) if forecast_values else fallback_daily_kwh
    )
    extrapolated_kwh = extrapolated_daily_kwh * extrapolated_days
    projected_month_kwh = observed_kwh + covered_kwh + extrapolated_kwh
    return {
        "observed_kwh": observed_kwh,
        "forecast_window_kwh": forecast_window_kwh,
        "forecast_covered_kwh": covered_kwh,
        "forecast_covered_days": covered_days,
        "forecast_horizon_days": len(forecast_values),
        "extrapolated_days": extrapolated_days,
        "extrapolated_daily_kwh": extrapolated_daily_kwh,
        "extrapolated_kwh": extrapolated_kwh,
        "projected_month_kwh": projected_month_kwh,
        "remaining_days": remaining_days,
    }


def _calculate_residential_bill(projected_kwh: float, options: dict[str, Any]) -> dict[str, Any]:
    voltage = str(options["voltage"])
    month = int(options["month"])
    tariff = RESIDENTIAL_TARIFFS[voltage]
    tiers = _tier_schedule(voltage, month)
    active = _active_tier(tiers, projected_kwh, month)
    breakdown = _tier_breakdown(
        tiers,
        projected_kwh,
        month=month,
        superuser_rate=float(tariff["superuser_rate_krw_per_kwh"]),
    )
    energy_charge_krw = math.floor(sum(item["charge_krw"] for item in breakdown))
    basic_charge_krw = int(active["basic_krw"])
    climate_charge_krw = math.floor(projected_kwh * float(options["climate_rate_krw_per_kwh"]))
    fuel_adjustment_charge_krw = math.floor(
        projected_kwh * float(options["fuel_adjustment_rate_krw_per_kwh"])
    )
    pre_tax_krw = max(
        0,
        math.floor(
            basic_charge_krw
            + energy_charge_krw
            + climate_charge_krw
            + fuel_adjustment_charge_krw
            - float(options["discount_krw"])
        ),
    )
    vat_krw = _round_half_up(pre_tax_krw * float(options["vat_rate"]))
    power_industry_fund_krw = _floor_to_tens(
        pre_tax_krw * float(options["power_industry_fund_rate"])
    )
    estimated_bill_krw = _floor_to_tens(pre_tax_krw + vat_krw + power_industry_fund_krw)
    next_tier = _next_tier_context(tiers, str(active["name"]), projected_kwh, month)
    return {
        "contract": {
            "type": "residential",
            "voltage": voltage,
            "label": tariff["label"],
        },
        "season": {
            "key": _season_key(month),
            "label": _season_label(month),
            "superuser_applies": _superuser_applies(month),
        },
        "source_version": TARIFF_SOURCE_VERSION,
        "sources": TARIFF_SOURCES,
        "active_tier": active["name"],
        "basic_charge_krw": basic_charge_krw,
        "energy_charge_krw": energy_charge_krw,
        "climate_charge_krw": climate_charge_krw,
        "fuel_adjustment_charge_krw": fuel_adjustment_charge_krw,
        "discount_krw": math.floor(float(options["discount_krw"])),
        "pre_tax_krw": pre_tax_krw,
        "vat_krw": vat_krw,
        "power_industry_fund_krw": power_industry_fund_krw,
        "estimated_bill_krw": estimated_bill_krw,
        "rates": {
            "climate_rate_krw_per_kwh": options["climate_rate_krw_per_kwh"],
            "fuel_adjustment_rate_krw_per_kwh": options["fuel_adjustment_rate_krw_per_kwh"],
            "vat_rate": options["vat_rate"],
            "power_industry_fund_rate": options["power_industry_fund_rate"],
        },
        "tier_schedule": _tier_schedule_display(
            tiers,
            month=month,
            superuser_rate=float(tariff["superuser_rate_krw_per_kwh"]),
        ),
        "tier_breakdown": breakdown,
        "next_tier": next_tier,
        "rounding": {
            "energy_charge": "floor to KRW",
            "vat": "round half up to KRW",
            "power_industry_fund": "floor to 10 KRW",
            "estimated_bill": "floor to 10 KRW",
        },
    }


def _power_risk_flags(usage: dict[str, Any], bill: dict[str, Any]) -> list[str]:
    flags: list[str] = []
    active_tier = str(bill["active_tier"])
    next_tier = bill.get("next_tier")
    if active_tier in {"3단계", "슈퍼유저"}:
        flags.append("high_progressive_tier")
    if next_tier and next_tier["remaining_kwh"] <= 20:
        flags.append("near_next_progressive_tier")
    if usage["extrapolated_days"] > 0:
        flags.append("month_end_projection_uses_extrapolation")
    if bill["fuel_adjustment_charge_krw"]:
        flags.append("fuel_adjustment_included")
    if bill["climate_charge_krw"]:
        flags.append("climate_environment_charge_included")
    return flags


def _power_status(active_tier: str, next_tier: dict[str, Any] | None) -> str:
    if active_tier in {"3단계", "슈퍼유저"}:
        return "critical"
    if active_tier == "2단계":
        return "warning"
    if next_tier and next_tier["remaining_kwh"] <= 20:
        return "warning"
    return "ok"


def _format_krw(value: int | float) -> str:
    return f"{int(round(value)):,}"


def _round_kwh(value: int | float) -> float:
    return round(float(value), 1)


def _format_kwh_label(value: int | float) -> str:
    rounded = _round_kwh(value)
    if rounded.is_integer():
        return str(int(rounded))
    return f"{rounded:.1f}"


def _format_tier_range(tier: dict[str, Any]) -> str:
    upper = tier.get("to_kwh")
    if upper is None:
        return f"{_format_kwh_label(tier['from_kwh'])}kWh 초과"
    return f"{_format_kwh_label(tier['from_kwh'])}~{_format_kwh_label(upper)}kWh"


def _compact_next_tier(next_tier: dict[str, Any] | None) -> dict[str, Any] | None:
    if not next_tier:
        return None
    return {
        "tier": next_tier["tier"],
        "threshold_kwh": _round_kwh(next_tier["threshold_kwh"]),
        "remaining_kwh": _round_kwh(next_tier["remaining_kwh"]),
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


def _build_power_llm_prompt(
    *,
    usage: dict[str, Any],
    bill: dict[str, Any],
    period: dict[str, Any],
    risk_flags: list[str],
    status: str,
    risk_text: str,
) -> dict[str, Any]:
    observed_kwh = _round_kwh(usage["observed_kwh"])
    forecast_to_month_end_kwh = _round_kwh(
        usage["forecast_covered_kwh"] + usage["extrapolated_kwh"]
    )
    projected_month_kwh = _round_kwh(usage["projected_month_kwh"])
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
        "estimated_bill": f"{_format_krw(bill['estimated_bill_krw'])} 원",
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


def _run_occupancy(req: UsecaseRequest) -> UsecaseResponse:
    power = _series_by_tokens(req, ("power", "load", "kwh", "plug"))
    co2 = _series_by_tokens(req, ("co2", "carbon"))
    wifi = _series_by_tokens(req, ("wifi", "client", "network"))

    power_score = _normalized_recent_level(power[0].values) if power else 0.0
    co2_score = _normalized_recent_level(co2[0].values) if co2 else 0.0
    wifi_score = _normalized_recent_level(wifi[0].values) if wifi else 0.0
    score = (power_score * 0.42) + (co2_score * 0.32) + (wifi_score * 0.26)
    occupied = score >= 0.55
    confidence = score if occupied else 1.0 - score
    status = "ok" if occupied else "warning"
    label = "occupied" if occupied else "unoccupied"
    description = (
        "최근 전력 부하, CO2, Wi-Fi activity가 기준 구간 대비 높아 재실 상태로 "
        "분류했습니다. 운영 데모에서는 이 설명 필드를 LLM 응답으로 교체할 수 있습니다."
        if occupied
        else "최근 센서 신호가 기준 구간 대비 낮아 비재실 상태로 분류했습니다. "
        "운영 데모에서는 이 설명 필드를 LLM 응답으로 교체할 수 있습니다."
    )

    return UsecaseResponse(
        usecase_id="occupancy_classification",
        title=USECASE_BY_ID["occupancy_classification"].title,
        kind="classification",
        status=status,
        label=label,
        confidence=round(confidence, 4),
        text_description=description,
        metrics=[
            _metric("재실 확률", f"{score * 100:.1f}", unit="%", status=status),
            _metric("전력 activity", f"{power_score * 100:.1f}", unit="%"),
            _metric("CO2 activity", f"{co2_score * 100:.1f}", unit="%"),
            _metric("Wi-Fi activity", f"{wifi_score * 100:.1f}", unit="%"),
        ],
        input_echo=_echo(req),
        raw={
            "features": {
                "power_score": power_score,
                "co2_score": co2_score,
                "wifi_score": wifi_score,
            },
            "classifier": "demo-weighted-activity",
        },
    )


def _run_power_tax(req: UsecaseRequest, forecast: ForecastResponse) -> UsecaseResponse:
    series = req.series[0]
    forecast_series = forecast.forecasts[0]
    tariff_options = _tariff_options(req, series)
    billing_series, billing_options, billing_window = _billing_series_for_tariff(
        series,
        tariff_options,
    )
    usage = _project_month_usage(billing_series, forecast_series.point, billing_options)
    bill = _calculate_residential_bill(usage["projected_month_kwh"], billing_options)
    period = {
        "year": billing_options["year"],
        "month": billing_options["month"],
        "days_in_month": billing_options["days_in_month"],
        "current_day": billing_options["current_day"],
        "remaining_days": usage["remaining_days"],
        "season": bill["season"],
        "billing_window": billing_window,
    }
    risk_flags = _power_risk_flags(usage, bill)
    tier = str(bill["active_tier"])
    status = _power_status(tier, bill.get("next_tier"))
    next_tier = bill.get("next_tier")
    if tier in {"3단계", "슈퍼유저"}:
        risk_text = "고위험 누진 구간에 들어간 것으로 계산됩니다."
    elif next_tier and next_tier["remaining_kwh"] <= 20:
        risk_text = f"{next_tier['tier']}까지 약 {next_tier['remaining_kwh']:.1f}kWh 남아 있습니다."
    elif tier == "2단계":
        risk_text = "2단계 누진 구간에 진입했지만 3단계까지는 여유가 있습니다."
    else:
        risk_text = "현재 예측 범위에서는 낮은 누진 구간을 유지할 가능성이 큽니다."

    description = (
        f"현재 누적 사용량은 {usage['observed_kwh']:.1f}kWh이고, 월말 예측치는 "
        f"{usage['projected_month_kwh']:.1f}kWh입니다. 적용 구간은 {tier}이며 "
        f"예상 전기요금은 약 {_format_krw(bill['estimated_bill_krw'])}원입니다. {risk_text}"
    )
    llm_prompt = _build_power_llm_prompt(
        usage=usage,
        bill=bill,
        period=period,
        risk_flags=risk_flags,
        status=status,
        risk_text=risk_text,
    )

    return UsecaseResponse(
        usecase_id="power_tax_forecast",
        title=USECASE_BY_ID["power_tax_forecast"].title,
        kind="forecasting",
        status=status,
        label=tier,
        confidence=0.82,
        text_description=description,
        metrics=[
            _metric("현재 누적 사용량", f"{usage['observed_kwh']:.1f}", unit="kWh"),
            _metric(
                "월말 예측 사용량", f"{usage['projected_month_kwh']:.1f}", unit="kWh", status=status
            ),
            _metric(
                "예상 전기요금", _format_krw(bill["estimated_bill_krw"]), unit="원", status=status
            ),
            _metric("누진 구간", tier, status=status),
        ],
        events=[
            UsecaseEvent(
                index=len(series.values) + len(forecast_series.point) - 1,
                label="projected_tier",
                severity=status,
                value=usage["projected_month_kwh"],
                description=risk_text,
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
            "llm_prompt": llm_prompt,
        },
    )


def _median_absolute_deviation(values: list[float], median: float) -> float:
    deviations = [abs(value - median) for value in values]
    return statistics.median(deviations) if deviations else 0.0


def _run_temperature_anomaly(req: UsecaseRequest) -> UsecaseResponse:
    series = _series_by_tokens(req, ("temp", "temperature", "ambient"))[0]
    values = list(series.values)
    median = statistics.median(values)
    mad = _median_absolute_deviation(values, median)
    scale = 1.4826 * mad
    if scale <= 0:
        scale = statistics.pstdev(values) or 1.0

    events: list[UsecaseEvent] = []
    max_score = 0.0
    for index, value in enumerate(values):
        score = abs(value - median) / scale
        offset = abs(value - median)
        delta = abs(value - values[index - 1]) if index > 0 else 0.0
        max_score = max(max_score, score)
        if score < 3.5 and (delta < 6.0 or offset < 3.0):
            continue
        severity = "critical" if score >= 5.0 or delta >= 9.0 else "warning"
        events.append(
            UsecaseEvent(
                index=index,
                label="temperature_outlier",
                severity=severity,
                value=value,
                description=(
                    f"step {index} 값이 기준 중앙값 {median:.1f}도 대비 크게 벗어났습니다."
                ),
            )
        )

    status = (
        "critical"
        if any(event.severity == "critical" for event in events)
        else ("warning" if events else "ok")
    )
    label = f"{len(events)} anomaly" if events else "normal"
    if events:
        peak = max(events, key=lambda event: abs((event.value or median) - median))
        description = (
            f"{_series_label(series, 'temperature')}에서 {len(events)}개의 이상온도 후보를 "
            f"탐지했습니다. 가장 큰 편차는 step {peak.index}의 {peak.value:.1f}도이며, "
            "설비 이상, 센서 오류, 급격한 외기 유입을 우선 확인하는 설명을 제공합니다."
        )
    else:
        description = (
            f"{_series_label(series, 'temperature')}는 기준 분포 안에서 움직이고 있으며 "
            "현재 이상온도 후보는 없습니다."
        )

    confidence = min(0.98, max(0.55, max_score / 6.0)) if events else 0.86
    return UsecaseResponse(
        usecase_id="temperature_anomaly",
        title=USECASE_BY_ID["temperature_anomaly"].title,
        kind="anomaly",
        status=status,
        label=label,
        confidence=round(confidence, 4),
        text_description=description,
        metrics=[
            _metric("중앙 온도", f"{median:.1f}", unit="°C"),
            _metric("최대 anomaly score", f"{max_score:.2f}", status=status),
            _metric("탐지 이벤트", str(len(events)), status=status),
        ],
        events=events[:8],
        input_echo=_echo(req),
        raw={
            "detector": "demo-robust-zscore-delta",
            "median": median,
            "scale": scale,
            "max_score": max_score,
        },
    )
