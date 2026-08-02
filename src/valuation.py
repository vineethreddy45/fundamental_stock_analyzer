from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DCFResult:
    enterprise_value: float
    equity_value: float
    intrinsic_value_per_share: float
    terminal_value: float
    present_value_terminal: float
    present_value_forecast: float
    projected_cash_flows: pd.DataFrame


def validate_dcf_inputs(
    base_fcff: float,
    growth_rate: float,
    discount_rate: float,
    terminal_growth_rate: float,
    shares_outstanding: float,
) -> None:
    if base_fcff <= 0:
        raise ValueError("Base FCFF must be greater than zero.")
    if shares_outstanding <= 0:
        raise ValueError("Shares outstanding must be greater than zero.")
    if discount_rate <= terminal_growth_rate:
        raise ValueError("Discount rate must be greater than terminal growth rate.")
    if growth_rate <= -1:
        raise ValueError("Growth rate must be greater than -100%.")


def calculate_dcf(
    base_fcff: float,
    growth_rate: float,
    discount_rate: float,
    terminal_growth_rate: float,
    forecast_years: int,
    net_debt: float,
    shares_outstanding: float,
) -> DCFResult:
    """Calculate a single-stage FCFF DCF.

    Rates are supplied as decimals. Net debt can be negative when cash exceeds debt.
    """
    validate_dcf_inputs(
        base_fcff=base_fcff,
        growth_rate=growth_rate,
        discount_rate=discount_rate,
        terminal_growth_rate=terminal_growth_rate,
        shares_outstanding=shares_outstanding,
    )
    if forecast_years < 1 or forecast_years > 30:
        raise ValueError("Forecast years must be between 1 and 30.")

    rows: list[dict[str, float | int]] = []
    fcff = float(base_fcff)
    present_value_forecast = 0.0

    for year in range(1, forecast_years + 1):
        fcff *= 1 + growth_rate
        discount_factor = (1 + discount_rate) ** year
        present_value = fcff / discount_factor
        present_value_forecast += present_value
        rows.append(
            {
                "Year": year,
                "Projected FCFF": fcff,
                "Discount Factor": discount_factor,
                "Present Value": present_value,
            }
        )

    terminal_fcff = fcff * (1 + terminal_growth_rate)
    terminal_value = terminal_fcff / (discount_rate - terminal_growth_rate)
    present_value_terminal = terminal_value / ((1 + discount_rate) ** forecast_years)
    enterprise_value = present_value_forecast + present_value_terminal
    equity_value = enterprise_value - net_debt
    intrinsic_value_per_share = equity_value / shares_outstanding

    return DCFResult(
        enterprise_value=enterprise_value,
        equity_value=equity_value,
        intrinsic_value_per_share=intrinsic_value_per_share,
        terminal_value=terminal_value,
        present_value_terminal=present_value_terminal,
        present_value_forecast=present_value_forecast,
        projected_cash_flows=pd.DataFrame(rows),
    )


def sensitivity_table(
    base_fcff: float,
    growth_rates: Iterable[float],
    discount_rates: Iterable[float],
    terminal_growth_rate: float,
    forecast_years: int,
    net_debt: float,
    shares_outstanding: float,
) -> pd.DataFrame:
    growth_rates = list(growth_rates)
    discount_rates = list(discount_rates)
    table = pd.DataFrame(index=discount_rates, columns=growth_rates, dtype=float)

    for discount_rate in discount_rates:
        for growth_rate in growth_rates:
            try:
                result = calculate_dcf(
                    base_fcff=base_fcff,
                    growth_rate=growth_rate,
                    discount_rate=discount_rate,
                    terminal_growth_rate=terminal_growth_rate,
                    forecast_years=forecast_years,
                    net_debt=net_debt,
                    shares_outstanding=shares_outstanding,
                )
                table.loc[discount_rate, growth_rate] = result.intrinsic_value_per_share
            except ValueError:
                table.loc[discount_rate, growth_rate] = np.nan

    table.index = [f"{rate:.1%}" for rate in table.index]
    table.columns = [f"{rate:.1%}" for rate in table.columns]
    table.index.name = "WACC"
    return table


def reverse_dcf_growth_rate(
    current_price: float,
    base_fcff: float,
    discount_rate: float,
    terminal_growth_rate: float,
    forecast_years: int,
    net_debt: float,
    shares_outstanding: float,
    lower_bound: float = -0.50,
    upper_bound: float = 0.60,
    tolerance: float = 1e-7,
    max_iterations: int = 200,
) -> float | None:
    """Find the annual FCFF growth rate implied by the current share price."""
    if current_price <= 0 or base_fcff <= 0 or shares_outstanding <= 0:
        return None

    def price_at_growth(growth: float) -> float:
        return calculate_dcf(
            base_fcff=base_fcff,
            growth_rate=growth,
            discount_rate=discount_rate,
            terminal_growth_rate=terminal_growth_rate,
            forecast_years=forecast_years,
            net_debt=net_debt,
            shares_outstanding=shares_outstanding,
        ).intrinsic_value_per_share

    try:
        low_price = price_at_growth(lower_bound)
        high_price = price_at_growth(upper_bound)
    except ValueError:
        return None

    if not min(low_price, high_price) <= current_price <= max(low_price, high_price):
        return None

    low, high = lower_bound, upper_bound
    for _ in range(max_iterations):
        mid = (low + high) / 2
        mid_price = price_at_growth(mid)
        if abs(mid_price - current_price) <= tolerance:
            return mid
        if mid_price < current_price:
            low = mid
        else:
            high = mid
    return (low + high) / 2
