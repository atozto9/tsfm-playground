"""Residential power-tariff calculation helpers for the power forecasting usecase."""

from __future__ import annotations

import calendar
import math
import statistics
from typing import Any

from .schemas import TimeSeriesIn, UsecaseRequest

TARIFF_SOURCE_VERSION = "kepco_residential_2025_07_demo"
TARIFF_SOURCES = [
    {
        "name": "KEPCO electricity bill calculator",
        "url": "https://home.kepco.co.kr/kepco/front/html/CY/J/A/CYJAPP010.html",
        "used_for": "bill calculation order and tax/fund rounding",
    },
    {
        "name": "KEEI/KESIS tariff table sourced from KEPCO",
        "url": (
            "https://www.kesis.net/FileDownloadAction.do?"
            "file=%2Fadmin%2Fadmin_RegList.jsp%2F20240513%2F216001715577966591_01.pdf"
        ),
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


def floor_to_tens(value: float) -> int:
    return int(math.floor(value / 10.0) * 10)


def round_half_up(value: float) -> int:
    return int(math.floor(value + 0.5))


def format_krw(value: int | float) -> str:
    return f"{int(round(value)):,}"


def round_kwh(value: int | float) -> float:
    return round(float(value), 1)


def format_kwh_label(value: int | float) -> str:
    rounded = round_kwh(value)
    if rounded.is_integer():
        return str(int(rounded))
    return f"{rounded:.1f}"


def resolve_tariff_options(req: UsecaseRequest, series: TimeSeriesIn) -> dict[str, Any]:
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


def billing_series_for_tariff(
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


def project_month_usage(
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


def calculate_residential_bill(projected_kwh: float, options: dict[str, Any]) -> dict[str, Any]:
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
    vat_krw = round_half_up(pre_tax_krw * float(options["vat_rate"]))
    power_industry_fund_krw = floor_to_tens(
        pre_tax_krw * float(options["power_industry_fund_rate"])
    )
    estimated_bill_krw = floor_to_tens(pre_tax_krw + vat_krw + power_industry_fund_krw)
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


def power_risk_flags(usage: dict[str, Any], bill: dict[str, Any]) -> list[str]:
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


def power_status(active_tier: str, next_tier: dict[str, Any] | None) -> str:
    if active_tier in {"3단계", "슈퍼유저"}:
        return "critical"
    if active_tier == "2단계":
        return "warning"
    if next_tier and next_tier["remaining_kwh"] <= 20:
        return "warning"
    return "ok"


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


def _power_industry_fund_rate(year: int, month: int) -> float:
    if (year, month) >= (2025, 7):
        return 0.027
    if (year, month) >= (2024, 7):
        return 0.032
    return 0.037


def _positive_values(values: list[float]) -> list[float]:
    return [max(0.0, float(value)) for value in values]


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
