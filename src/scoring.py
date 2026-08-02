from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ScoreResult:
    total: float
    details: pd.DataFrame
    label: str


def _cagr(series: pd.Series) -> float | None:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if len(clean) < 2 or clean.iloc[0] <= 0 or clean.iloc[-1] <= 0:
        return None
    periods = len(clean) - 1
    return float((clean.iloc[-1] / clean.iloc[0]) ** (1 / periods) - 1)


def _score_band(value: float | None, bands: list[tuple[float, float]], maximum: float) -> float:
    if value is None or not np.isfinite(value):
        return 0.0
    for threshold, score in bands:
        if value >= threshold:
            return min(score, maximum)
    return 0.0


def calculate_quality_score(
    annual_metrics: pd.DataFrame,
    info: dict,
    valuation_discount: float | None,
) -> ScoreResult:
    rows: list[dict[str, object]] = []

    revenue_cagr = _cagr(annual_metrics.get("Revenue", pd.Series(dtype=float)))
    revenue_score = _score_band(
        revenue_cagr,
        [(0.15, 10), (0.10, 9), (0.05, 7), (0.00, 4)],
        10,
    )
    rows.append({"Category": "Revenue growth", "Value": revenue_cagr, "Score": revenue_score, "Max": 10})

    operating_margin = None
    if "Operating Margin" in annual_metrics:
        values = pd.to_numeric(annual_metrics["Operating Margin"], errors="coerce").dropna()
        operating_margin = float(values.tail(3).median()) if not values.empty else None
    margin_score = _score_band(
        operating_margin,
        [(0.25, 10), (0.15, 8), (0.08, 6), (0.00, 3)],
        10,
    )
    rows.append({"Category": "Operating margin", "Value": operating_margin, "Score": margin_score, "Max": 10})

    fcf_positive_ratio = None
    fcf_margin = None
    if "Free Cash Flow" in annual_metrics:
        fcf = pd.to_numeric(annual_metrics["Free Cash Flow"], errors="coerce").dropna().tail(5)
        if not fcf.empty:
            fcf_positive_ratio = float((fcf > 0).mean())
    if "FCF Margin" in annual_metrics:
        values = pd.to_numeric(annual_metrics["FCF Margin"], errors="coerce").dropna()
        fcf_margin = float(values.tail(3).median()) if not values.empty else None
    fcf_score = 0.0
    if fcf_positive_ratio is not None:
        fcf_score += 6 * fcf_positive_ratio
    if fcf_margin is not None:
        fcf_score += _score_band(fcf_margin, [(0.20, 4), (0.10, 3), (0.05, 2), (0.00, 1)], 4)
    rows.append({"Category": "Free cash flow", "Value": fcf_margin, "Score": min(fcf_score, 10), "Max": 10})

    roe = info.get("returnOnEquity")
    if roe is None and "ROE" in annual_metrics:
        values = pd.to_numeric(annual_metrics["ROE"], errors="coerce").dropna()
        roe = float(values.tail(3).median()) if not values.empty else None
    roe_score = _score_band(roe, [(0.25, 10), (0.15, 8), (0.10, 6), (0.05, 3)], 10)
    rows.append({"Category": "Return on equity", "Value": roe, "Score": roe_score, "Max": 10})

    debt_to_ebitda = info.get("debtToEbitda")
    debt_to_equity = info.get("debtToEquity")
    debt_score = 0.0
    debt_value = None
    try:
        if debt_to_ebitda is not None and np.isfinite(float(debt_to_ebitda)):
            debt_value = float(debt_to_ebitda)
            debt_score = 15 if debt_value <= 1 else 12 if debt_value <= 2 else 8 if debt_value <= 3 else 3 if debt_value <= 4 else 0
        elif debt_to_equity is not None and np.isfinite(float(debt_to_equity)):
            debt_value = float(debt_to_equity) / 100.0
            debt_score = 15 if debt_value <= 0.3 else 12 if debt_value <= 0.7 else 8 if debt_value <= 1.2 else 3 if debt_value <= 2 else 0
    except (TypeError, ValueError):
        debt_score = 0.0
    rows.append({"Category": "Balance sheet", "Value": debt_value, "Score": debt_score, "Max": 15})

    interest_coverage = None
    if "EBIT" in annual_metrics:
        ebit = pd.to_numeric(annual_metrics["EBIT"], errors="coerce").dropna()
        interest = info.get("interestExpense")
        try:
            if interest and not ebit.empty:
                interest_coverage = float(ebit.iloc[-1] / abs(float(interest)))
        except (TypeError, ValueError, ZeroDivisionError):
            interest_coverage = None
    coverage_score = _score_band(interest_coverage, [(10, 10), (5, 8), (3, 5), (1.5, 2)], 10)
    rows.append({"Category": "Interest safety", "Value": interest_coverage, "Score": coverage_score, "Max": 10})

    current_ratio = info.get("currentRatio")
    liquidity_score = 0.0
    try:
        ratio = float(current_ratio)
        if np.isfinite(ratio):
            liquidity_score = 5 if 1.2 <= ratio <= 3 else 4 if ratio >= 1 else 2 if ratio >= 0.8 else 0
    except (TypeError, ValueError):
        ratio = None
    rows.append({"Category": "Liquidity", "Value": ratio, "Score": liquidity_score, "Max": 5})

    dilution_rate = None
    dilution_score = 0.0
    if "Diluted Shares" in annual_metrics:
        shares = pd.to_numeric(annual_metrics["Diluted Shares"], errors="coerce").dropna()
        dilution_rate = _cagr(shares)
        if dilution_rate is not None:
            dilution_score = 10 if dilution_rate <= 0 else 8 if dilution_rate <= 0.01 else 5 if dilution_rate <= 0.03 else 2 if dilution_rate <= 0.05 else 0
    rows.append({"Category": "Shareholder dilution", "Value": dilution_rate, "Score": dilution_score, "Max": 10})

    valuation_score = 0.0
    if valuation_discount is not None and np.isfinite(valuation_discount):
        valuation_score = 20 if valuation_discount >= 0.30 else 16 if valuation_discount >= 0.20 else 12 if valuation_discount >= 0.10 else 8 if valuation_discount >= 0 else 3 if valuation_discount >= -0.20 else 0
    rows.append({"Category": "Valuation", "Value": valuation_discount, "Score": valuation_score, "Max": 20})

    details = pd.DataFrame(rows)
    total = float(details["Score"].sum())
    label = "Strong candidate" if total >= 80 else "Watchlist" if total >= 70 else "Needs larger safety margin" if total >= 60 else "High caution"
    return ScoreResult(total=total, details=details, label=label)
