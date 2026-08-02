import pandas as pd

from src.data import build_annual_metrics, find_statement_row


def test_find_statement_row_case_insensitive():
    frame = pd.DataFrame({pd.Timestamp("2025-12-31"): [100]}, index=["Total Revenue"])
    row = find_statement_row(frame, ["total revenue"])
    assert row.iloc[0] == 100


def test_build_annual_metrics_calculates_fcf_and_fcff():
    date = pd.Timestamp("2025-12-31")
    income = pd.DataFrame(
        {date: [1000, 200, 150, 40, 10]},
        index=["Total Revenue", "Operating Income", "Pretax Income", "Tax Provision", "Interest Expense"],
    )
    balance = pd.DataFrame(
        {date: [1500, 700, 300, 100]},
        index=["Total Assets", "Stockholders Equity", "Total Debt", "Cash And Cash Equivalents"],
    )
    cash = pd.DataFrame(
        {date: [180, -50]},
        index=["Operating Cash Flow", "Capital Expenditure"],
    )
    metrics = build_annual_metrics(income, balance, cash)
    assert metrics.loc[date, "Free Cash Flow"] == 130
    assert metrics.loc[date, "Net Debt"] == 200
    assert metrics.loc[date, "Estimated FCFF"] > 130
