import math

from src.valuation import calculate_dcf, reverse_dcf_growth_rate, sensitivity_table


def test_calculate_dcf_matches_manual_structure():
    result = calculate_dcf(
        base_fcff=100.0,
        growth_rate=0.08,
        discount_rate=0.10,
        terminal_growth_rate=0.03,
        forecast_years=5,
        net_debt=0.0,
        shares_outstanding=50.0,
    )
    assert result.enterprise_value > 0
    assert result.intrinsic_value_per_share > 0
    assert len(result.projected_cash_flows) == 5
    assert math.isclose(result.equity_value, result.enterprise_value, rel_tol=1e-12)


def test_net_debt_reduces_equity_value():
    no_debt = calculate_dcf(100, 0.05, 0.10, 0.025, 5, 0, 10)
    with_debt = calculate_dcf(100, 0.05, 0.10, 0.025, 5, 200, 10)
    assert math.isclose(no_debt.equity_value - with_debt.equity_value, 200, rel_tol=1e-12)


def test_reverse_dcf_recovers_growth_rate():
    expected_growth = 0.07
    result = calculate_dcf(100, expected_growth, 0.10, 0.025, 5, 50, 20)
    implied = reverse_dcf_growth_rate(
        current_price=result.intrinsic_value_per_share,
        base_fcff=100,
        discount_rate=0.10,
        terminal_growth_rate=0.025,
        forecast_years=5,
        net_debt=50,
        shares_outstanding=20,
    )
    assert implied is not None
    assert math.isclose(implied, expected_growth, abs_tol=1e-5)


def test_sensitivity_table_shape():
    table = sensitivity_table(100, [0.03, 0.05], [0.09, 0.10, 0.11], 0.02, 5, 0, 10)
    assert table.shape == (3, 2)
