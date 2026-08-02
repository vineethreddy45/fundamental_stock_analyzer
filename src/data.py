from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import pandas as pd


@dataclass
class StockData:
    ticker: str
    info: dict[str, Any]
    history: pd.DataFrame
    income_statement: pd.DataFrame
    balance_sheet: pd.DataFrame
    cash_flow: pd.DataFrame
    annual_metrics: pd.DataFrame


def _empty_frame() -> pd.DataFrame:
    return pd.DataFrame()


def _safe_statement(loader) -> pd.DataFrame:
    try:
        frame = loader()
        return frame if isinstance(frame, pd.DataFrame) else _empty_frame()
    except Exception:
        return _empty_frame()


def _safe_info(stock: Any) -> dict[str, Any]:
    try:
        return stock.get_info() or {}
    except Exception:
        try:
            return stock.info or {}
        except Exception:
            return {}


def find_statement_row(
    statement: pd.DataFrame,
    candidates: Iterable[str],
) -> pd.Series:
    if statement.empty:
        return pd.Series(dtype=float)

    normalized_index = {str(index).strip().lower(): index for index in statement.index}
    for candidate in candidates:
        exact = normalized_index.get(candidate.strip().lower())
        if exact is not None:
            return pd.to_numeric(statement.loc[exact], errors="coerce")

    for candidate in candidates:
        candidate_lower = candidate.strip().lower()
        for normalized, original in normalized_index.items():
            if candidate_lower in normalized:
                return pd.to_numeric(statement.loc[original], errors="coerce")

    return pd.Series(dtype=float)


def _align_series(series: pd.Series, columns: pd.Index) -> pd.Series:
    if series.empty:
        return pd.Series(index=columns, dtype=float)
    return pd.to_numeric(series.reindex(columns), errors="coerce")


def build_annual_metrics(
    income_statement: pd.DataFrame,
    balance_sheet: pd.DataFrame,
    cash_flow: pd.DataFrame,
) -> pd.DataFrame:
    columns = income_statement.columns
    if len(columns) == 0:
        columns = cash_flow.columns
    if len(columns) == 0:
        columns = balance_sheet.columns
    if len(columns) == 0:
        return pd.DataFrame()

    revenue = _align_series(
        find_statement_row(income_statement, ["Total Revenue", "Operating Revenue", "Revenue"]),
        columns,
    )
    ebit = _align_series(
        find_statement_row(income_statement, ["EBIT", "Operating Income"]),
        columns,
    )
    net_income = _align_series(
        find_statement_row(income_statement, ["Net Income", "Net Income Common Stockholders"]),
        columns,
    )
    pretax_income = _align_series(
        find_statement_row(income_statement, ["Pretax Income", "Income Before Tax"]),
        columns,
    )
    tax_provision = _align_series(
        find_statement_row(income_statement, ["Tax Provision", "Income Tax Expense"]),
        columns,
    )
    interest_expense = _align_series(
        find_statement_row(
            income_statement,
            ["Interest Expense", "Interest Expense Non Operating", "Net Non Operating Interest Income Expense"],
        ),
        columns,
    ).abs()
    operating_cash_flow = _align_series(
        find_statement_row(cash_flow, ["Operating Cash Flow", "Total Cash From Operating Activities"]),
        columns,
    )
    capex = _align_series(
        find_statement_row(cash_flow, ["Capital Expenditure", "Capital Expenditures"]),
        columns,
    ).abs()
    reported_fcf = _align_series(
        find_statement_row(cash_flow, ["Free Cash Flow"]),
        columns,
    )

    calculated_fcf = operating_cash_flow - capex
    fcf = reported_fcf.where(reported_fcf.notna(), calculated_fcf)

    tax_rate = (tax_provision / pretax_income.replace(0, np.nan)).clip(lower=0.0, upper=0.35)
    tax_rate = tax_rate.fillna(0.21)
    estimated_fcff = operating_cash_flow + interest_expense * (1 - tax_rate) - capex

    gross_profit = _align_series(
        find_statement_row(income_statement, ["Gross Profit"]),
        columns,
    )
    total_assets = _align_series(
        find_statement_row(balance_sheet, ["Total Assets"]),
        columns,
    )
    stockholders_equity = _align_series(
        find_statement_row(
            balance_sheet,
            ["Stockholders Equity", "Total Stockholder Equity", "Common Stock Equity"],
        ),
        columns,
    )
    total_debt = _align_series(
        find_statement_row(balance_sheet, ["Total Debt"]),
        columns,
    )
    cash = _align_series(
        find_statement_row(
            balance_sheet,
            ["Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents", "Cash"],
        ),
        columns,
    )
    diluted_shares = _align_series(
        find_statement_row(
            income_statement,
            ["Diluted Average Shares", "Diluted Shares", "Basic Average Shares"],
        ),
        columns,
    )

    frame = pd.DataFrame(
        {
            "Revenue": revenue,
            "Gross Profit": gross_profit,
            "EBIT": ebit,
            "Net Income": net_income,
            "Operating Cash Flow": operating_cash_flow,
            "Capital Expenditure": capex,
            "Free Cash Flow": fcf,
            "Estimated FCFF": estimated_fcff,
            "Tax Rate": tax_rate,
            "Total Assets": total_assets,
            "Stockholders Equity": stockholders_equity,
            "Total Debt": total_debt,
            "Cash": cash,
            "Net Debt": total_debt - cash,
            "Diluted Shares": diluted_shares,
        }
    )

    frame.index = pd.to_datetime(frame.index, errors="coerce")
    frame = frame[~frame.index.isna()].sort_index()
    frame["Gross Margin"] = frame["Gross Profit"] / frame["Revenue"].replace(0, np.nan)
    frame["Operating Margin"] = frame["EBIT"] / frame["Revenue"].replace(0, np.nan)
    frame["FCF Margin"] = frame["Free Cash Flow"] / frame["Revenue"].replace(0, np.nan)
    frame["ROE"] = frame["Net Income"] / frame["Stockholders Equity"].replace(0, np.nan)
    frame["ROA"] = frame["Net Income"] / frame["Total Assets"].replace(0, np.nan)
    return frame


def load_stock_data(ticker: str, price_period: str = "5y") -> StockData:
    try:
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError("yfinance is not installed. Run: pip install -r requirements.txt") from exc

    symbol = ticker.strip().upper()
    if not symbol:
        raise ValueError("Ticker cannot be blank.")

    stock = yf.Ticker(symbol)
    info = _safe_info(stock)
    history = _safe_statement(lambda: stock.history(period=price_period, auto_adjust=True))
    income = _safe_statement(lambda: stock.get_income_stmt(freq="yearly"))
    balance = _safe_statement(lambda: stock.get_balance_sheet(freq="yearly"))
    cash_flow = _safe_statement(lambda: stock.get_cash_flow(freq="yearly"))

    if history.empty and not info and income.empty:
        raise ValueError(f"No market or financial data found for {symbol}.")

    annual_metrics = build_annual_metrics(income, balance, cash_flow)
    return StockData(
        ticker=symbol,
        info=info,
        history=history,
        income_statement=income,
        balance_sheet=balance,
        cash_flow=cash_flow,
        annual_metrics=annual_metrics,
    )


def first_number(values: Iterable[Any], default: float = np.nan) -> float:
    for value in values:
        try:
            number = float(value)
            if np.isfinite(number):
                return number
        except (TypeError, ValueError):
            continue
    return float(default)


def current_price(data: StockData) -> float:
    info = data.info
    fast_candidates = [
        info.get("currentPrice"),
        info.get("regularMarketPrice"),
        info.get("previousClose"),
    ]
    if not data.history.empty and "Close" in data.history.columns:
        fast_candidates.insert(0, data.history["Close"].dropna().iloc[-1])
    return first_number(fast_candidates)


def latest_metric(data: StockData, column: str, default: float = np.nan) -> float:
    if data.annual_metrics.empty or column not in data.annual_metrics.columns:
        return float(default)
    series = pd.to_numeric(data.annual_metrics[column], errors="coerce").dropna()
    return float(series.iloc[-1]) if not series.empty else float(default)


def normalized_metric(
    data: StockData,
    column: str,
    years: int = 3,
    positive_only: bool = False,
) -> float:
    if data.annual_metrics.empty or column not in data.annual_metrics.columns:
        return float("nan")
    series = pd.to_numeric(data.annual_metrics[column], errors="coerce").dropna().tail(years)
    if positive_only:
        series = series[series > 0]
    return float(series.median()) if not series.empty else float("nan")
