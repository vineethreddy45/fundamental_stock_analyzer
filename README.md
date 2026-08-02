# Fundamental Stock Analyzer

A Streamlit application for evaluating publicly traded companies using:

- Live market and financial-statement data from `yfinance`
- Historical revenue, margins, earnings, cash flow, debt, and share count
- Editable bear/base/bull FCFF discounted cash-flow scenarios
- Margin-of-safety purchase price
- Growth-versus-WACC sensitivity table
- Reverse DCF market-implied growth
- A 100-point fundamental quality score
- An investment-thesis checklist and downloadable reports

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL shown by Streamlit, normally `http://localhost:8501`.

## Ticker examples

- U.S.: `AAPL`, `MSFT`, `GOOGL`
- India NSE: `RELIANCE.NS`, `TCS.NS`, `HDFCBANK.NS`
- India BSE: use the applicable `.BO` symbol

## DCF methodology

The app estimates free cash flow to the firm as:

```text
FCFF = Operating Cash Flow + Interest Expense × (1 − Tax Rate) − Capital Expenditure
```

It projects FCFF, discounts it at WACC, adds a Gordon-growth terminal value, subtracts net debt, and divides by shares outstanding.

All model inputs are editable because automated financial data can contain missing, restated, or differently classified line items.

## Tests

```bash
pytest -q
```

## Docker

```bash
docker build -t fundamental-stock-analyzer .
docker run --rm -p 8501:8501 fundamental-stock-analyzer
```

## Limitations

This is an educational research tool, not financial advice. Market data may be delayed or incomplete. Validate important figures against audited annual and quarterly filings. DCF output is highly sensitive to growth, discount-rate, terminal-growth, debt, and share-count assumptions.
