from __future__ import annotations

import io
import math

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data import current_price, latest_metric, load_stock_data, normalized_metric
from src.formatting import human_number, multiple, percentage
from src.scoring import calculate_quality_score
from src.valuation import calculate_dcf, reverse_dcf_growth_rate, sensitivity_table


st.set_page_config(
    page_title="Fundamental Stock Analyzer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container {padding-top: 1.5rem; padding-bottom: 3rem;}
        [data-testid="stMetric"] {background: rgba(128,128,128,0.06); border: 1px solid rgba(128,128,128,0.18); padding: 0.75rem; border-radius: 0.8rem;}
        .small-note {font-size: 0.85rem; opacity: 0.75;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=1800, show_spinner=False)
def get_stock_data(ticker: str, price_period: str):
    return load_stock_data(ticker, price_period)


def safe_float(value, default=np.nan) -> float:
    try:
        value = float(value)
        return value if np.isfinite(value) else float(default)
    except (TypeError, ValueError):
        return float(default)


def format_metric_value(row: pd.Series) -> str:
    category = str(row["Category"])
    value = row["Value"]
    if pd.isna(value):
        return "N/A"
    if category in {"Revenue growth", "Operating margin", "Free cash flow", "Return on equity", "Shareholder dilution", "Valuation"}:
        return percentage(float(value))
    if category in {"Balance sheet", "Interest safety", "Liquidity"}:
        return multiple(float(value))
    return str(value)


def make_export(
    ticker: str,
    company_name: str,
    price: float,
    intrinsic_value: float,
    buy_below: float,
    score: float,
    assumptions: pd.DataFrame,
    score_details: pd.DataFrame,
) -> bytes:
    output = io.StringIO()
    output.write("Fundamental Stock Analysis\n")
    output.write(f"Ticker,{ticker}\n")
    output.write(f"Company,{company_name}\n")
    output.write(f"Current Price,{price:.4f}\n")
    output.write(f"Base Intrinsic Value,{intrinsic_value:.4f}\n")
    output.write(f"Buy Below Price,{buy_below:.4f}\n")
    output.write(f"Quality Score,{score:.1f}/100\n\n")
    output.write("DCF Assumptions\n")
    assumptions.to_csv(output, index=False)
    output.write("\nScorecard\n")
    score_details.to_csv(output, index=False)
    return output.getvalue().encode("utf-8")


st.title("Fundamental Stock Analyzer")
st.caption("Evaluate business quality, financial strength, and intrinsic value with an editable FCFF discounted cash-flow model.")

with st.sidebar:
    st.header("Stock Selection")
    ticker = st.text_input("Ticker", value="AAPL", help="Examples: AAPL, MSFT, RELIANCE.NS").strip().upper()
    price_period = st.selectbox("Price history", ["1y", "2y", "5y", "10y", "max"], index=2)
    refresh = st.button("Refresh data", use_container_width=True)
    if refresh:
        get_stock_data.clear()
    st.divider()
    st.subheader("Model Defaults")
    forecast_years = st.slider("Forecast years", 3, 10, 5)
    margin_of_safety = st.slider("Margin of safety", 0, 50, 25, format="%d%%") / 100
    normalization_years = st.slider("FCFF normalization years", 1, 5, 3)

if not ticker:
    st.info("Enter a ticker to begin.")
    st.stop()

try:
    with st.spinner(f"Loading {ticker}..."):
        data = get_stock_data(ticker, price_period)
except Exception as exc:
    st.error(f"Unable to load {ticker}: {exc}")
    st.info("Verify the ticker and internet access. Indian tickers typically use .NS or .BO suffixes.")
    st.stop()

info = data.info
company_name = info.get("longName") or info.get("shortName") or ticker
sector = info.get("sector", "N/A")
industry = info.get("industry", "N/A")
price = current_price(data)
market_cap = safe_float(info.get("marketCap"))
trailing_pe = safe_float(info.get("trailingPE"))
forward_pe = safe_float(info.get("forwardPE"))
ev_to_ebitda = safe_float(info.get("enterpriseToEbitda"))

latest_fcff = latest_metric(data, "Estimated FCFF")
normalized_fcff = normalized_metric(data, "Estimated FCFF", years=normalization_years, positive_only=True)
if not np.isfinite(normalized_fcff):
    normalized_fcff = normalized_metric(data, "Free Cash Flow", years=normalization_years, positive_only=True)
if not np.isfinite(normalized_fcff):
    normalized_fcff = max(safe_float(info.get("freeCashflow"), 0.0), 0.0)

net_debt = latest_metric(data, "Net Debt")
if not np.isfinite(net_debt):
    net_debt = safe_float(info.get("totalDebt"), 0.0) - safe_float(info.get("totalCash"), 0.0)
shares = safe_float(info.get("sharesOutstanding"))
if not np.isfinite(shares) or shares <= 0:
    shares = latest_metric(data, "Diluted Shares")

st.subheader(company_name)
st.caption(f"{ticker} · {sector} · {industry}")

metric_cols = st.columns(6)
metric_cols[0].metric("Price", human_number(price))
metric_cols[1].metric("Market Cap", human_number(market_cap))
metric_cols[2].metric("Trailing P/E", multiple(trailing_pe))
metric_cols[3].metric("Forward P/E", multiple(forward_pe))
metric_cols[4].metric("EV/EBITDA", multiple(ev_to_ebitda))
metric_cols[5].metric("Normalized FCFF", human_number(normalized_fcff))

if normalized_fcff <= 0 or not np.isfinite(shares) or shares <= 0:
    st.warning("Automatic DCF inputs are incomplete. Enter a positive FCFF and valid share count in the Intrinsic Value tab.")

overview_tab, financials_tab, dcf_tab, score_tab, checklist_tab = st.tabs(
    ["Overview", "Financial History", "Intrinsic Value", "Quality Score", "Investment Checklist"]
)

with overview_tab:
    left, right = st.columns([2, 1])
    with left:
        st.subheader("Price History")
        if not data.history.empty and "Close" in data.history.columns:
            price_frame = data.history.reset_index()
            date_column = price_frame.columns[0]
            fig = px.line(price_frame, x=date_column, y="Close")
            fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), yaxis_title="Adjusted price", xaxis_title="")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Price history is unavailable.")
    with right:
        st.subheader("Business Snapshot")
        st.write(info.get("longBusinessSummary", "Business description unavailable."))
        employees = info.get("fullTimeEmployees")
        employees_text = f"{employees:,}" if isinstance(employees, int) else "N/A"
        st.markdown(
            f"**Country:** {info.get('country', 'N/A')}  \
"
            f"**Employees:** {employees_text}"
        )
        website = info.get("website")
        if website:
            st.link_button("Company website", website)

    st.subheader("Operating Trends")
    annual = data.annual_metrics.copy()
    if not annual.empty:
        annual_display = annual.reset_index().rename(columns={"index": "Fiscal Year"})
        annual_display["Fiscal Year"] = annual_display["Fiscal Year"].dt.year.astype(str)
        trend_columns = [column for column in ["Revenue", "EBIT", "Free Cash Flow", "Estimated FCFF"] if column in annual_display]
        melted = annual_display.melt(id_vars="Fiscal Year", value_vars=trend_columns, var_name="Metric", value_name="Value")
        fig = px.bar(melted, x="Fiscal Year", y="Value", color="Metric", barmode="group")
        fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), yaxis_title="Reported currency", xaxis_title="")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Annual statements are unavailable for this ticker.")

with financials_tab:
    annual = data.annual_metrics.copy()
    if annual.empty:
        st.info("No annual financial statement data is available.")
    else:
        display = annual.copy().sort_index(ascending=False)
        display.index = display.index.year
        currency_columns = [
            "Revenue", "Gross Profit", "EBIT", "Net Income", "Operating Cash Flow",
            "Capital Expenditure", "Free Cash Flow", "Estimated FCFF", "Total Assets",
            "Stockholders Equity", "Total Debt", "Cash", "Net Debt",
        ]
        percentage_columns = ["Tax Rate", "Gross Margin", "Operating Margin", "FCF Margin", "ROE", "ROA"]
        formatted = display.copy()
        for column in currency_columns:
            if column in formatted:
                formatted[column] = formatted[column].map(human_number)
        for column in percentage_columns:
            if column in formatted:
                formatted[column] = formatted[column].map(percentage)
        if "Diluted Shares" in formatted:
            formatted["Diluted Shares"] = formatted["Diluted Shares"].map(lambda value: human_number(value, currency=""))
        st.dataframe(formatted, use_container_width=True)

        chart_metric = st.selectbox(
            "Chart metric",
            [column for column in ["Revenue", "EBIT", "Net Income", "Free Cash Flow", "Estimated FCFF", "Operating Margin", "ROE"] if column in annual],
        )
        chart = annual[[chart_metric]].dropna().reset_index()
        fig = px.line(chart, x="index", y=chart_metric, markers=True)
        fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), xaxis_title="Fiscal year")
        st.plotly_chart(fig, use_container_width=True)

with dcf_tab:
    st.subheader("FCFF Discounted Cash-Flow Model")
    st.caption("FCFF is estimated as operating cash flow + after-tax interest expense − capital expenditure. Enterprise value is reduced by net debt.")

    input_col1, input_col2, input_col3 = st.columns(3)
    with input_col1:
        base_fcff = st.number_input(
            "Normalized annual FCFF",
            min_value=0.0,
            value=float(max(normalized_fcff, 0.0)) if np.isfinite(normalized_fcff) else 0.0,
            step=max(abs(float(normalized_fcff)) * 0.05, 1_000_000.0) if np.isfinite(normalized_fcff) else 1_000_000.0,
            format="%.2f",
        )
    with input_col2:
        model_net_debt = st.number_input("Net debt", value=float(net_debt) if np.isfinite(net_debt) else 0.0, step=1_000_000.0, format="%.2f")
    with input_col3:
        model_shares = st.number_input("Shares outstanding", min_value=1.0, value=float(shares) if np.isfinite(shares) and shares > 0 else 1.0, step=1_000_000.0, format="%.2f")

    st.markdown("#### Scenario assumptions")
    assumptions = pd.DataFrame(
        {
            "Scenario": ["Bear", "Base", "Bull"],
            "Growth Rate": [0.03, 0.07, 0.11],
            "WACC": [0.115, 0.10, 0.09],
            "Terminal Growth": [0.02, 0.025, 0.03],
        }
    )
    edited = st.data_editor(
        assumptions,
        hide_index=True,
        use_container_width=True,
        column_config={
            "Scenario": st.column_config.TextColumn(disabled=True),
            "Growth Rate": st.column_config.NumberColumn(format="%.1f%%", min_value=-0.20, max_value=0.40, step=0.005),
            "WACC": st.column_config.NumberColumn(format="%.1f%%", min_value=0.04, max_value=0.30, step=0.005),
            "Terminal Growth": st.column_config.NumberColumn(format="%.1f%%", min_value=-0.02, max_value=0.06, step=0.005),
        },
        key="scenario_editor",
    )

    results: dict[str, object] = {}
    errors: list[str] = []
    for _, row in edited.iterrows():
        scenario = str(row["Scenario"])
        try:
            results[scenario] = calculate_dcf(
                base_fcff=base_fcff,
                growth_rate=float(row["Growth Rate"]),
                discount_rate=float(row["WACC"]),
                terminal_growth_rate=float(row["Terminal Growth"]),
                forecast_years=forecast_years,
                net_debt=model_net_debt,
                shares_outstanding=model_shares,
            )
        except ValueError as exc:
            errors.append(f"{scenario}: {exc}")

    if errors:
        for error in errors:
            st.error(error)

    base_result = results.get("Base")
    base_intrinsic_value = base_result.intrinsic_value_per_share if base_result else float("nan")
    buy_below = base_intrinsic_value * (1 - margin_of_safety) if np.isfinite(base_intrinsic_value) else float("nan")
    upside = base_intrinsic_value / price - 1 if np.isfinite(base_intrinsic_value) and np.isfinite(price) and price > 0 else float("nan")

    result_columns = st.columns(4)
    result_columns[0].metric("Base intrinsic value", human_number(base_intrinsic_value))
    result_columns[1].metric("Buy below", human_number(buy_below), help=f"Base value less {margin_of_safety:.0%} margin of safety")
    result_columns[2].metric("Upside / downside", percentage(upside))
    result_columns[3].metric("Current price", human_number(price))

    if results:
        chart_data = pd.DataFrame(
            [{"Scenario": name, "Intrinsic Value": result.intrinsic_value_per_share} for name, result in results.items()]
        )
        fig = go.Figure()
        fig.add_bar(x=chart_data["Scenario"], y=chart_data["Intrinsic Value"], name="Intrinsic value")
        if np.isfinite(price):
            fig.add_hline(y=price, line_dash="dash", annotation_text="Current price")
        fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), yaxis_title="Value per share")
        st.plotly_chart(fig, use_container_width=True)

    if base_result:
        detail_col, sensitivity_col = st.columns([1, 1.2])
        with detail_col:
            st.markdown("#### Base-case value bridge")
            bridge = pd.DataFrame(
                {
                    "Component": ["PV of forecast FCFF", "PV of terminal value", "Enterprise value", "Less net debt", "Equity value"],
                    "Value": [
                        base_result.present_value_forecast,
                        base_result.present_value_terminal,
                        base_result.enterprise_value,
                        model_net_debt,
                        base_result.equity_value,
                    ],
                }
            )
            bridge["Value"] = bridge["Value"].map(human_number)
            st.dataframe(bridge, hide_index=True, use_container_width=True)
            terminal_share = base_result.present_value_terminal / base_result.enterprise_value if base_result.enterprise_value else np.nan
            st.write(f"Terminal value represents **{percentage(terminal_share)}** of enterprise value.")

            base_row = edited.loc[edited["Scenario"] == "Base"].iloc[0]
            implied_growth = reverse_dcf_growth_rate(
                current_price=price,
                base_fcff=base_fcff,
                discount_rate=float(base_row["WACC"]),
                terminal_growth_rate=float(base_row["Terminal Growth"]),
                forecast_years=forecast_years,
                net_debt=model_net_debt,
                shares_outstanding=model_shares,
            )
            st.metric("Market-implied FCFF growth", percentage(implied_growth) if implied_growth is not None else "Outside search range")

        with sensitivity_col:
            st.markdown("#### Sensitivity: growth vs. WACC")
            base_row = edited.loc[edited["Scenario"] == "Base"].iloc[0]
            base_growth = float(base_row["Growth Rate"])
            base_wacc = float(base_row["WACC"])
            growth_rates = np.linspace(max(-0.10, base_growth - 0.04), min(0.30, base_growth + 0.04), 5)
            discount_rates = np.linspace(max(0.05, base_wacc - 0.02), min(0.25, base_wacc + 0.02), 5)
            table = sensitivity_table(
                base_fcff=base_fcff,
                growth_rates=growth_rates,
                discount_rates=discount_rates,
                terminal_growth_rate=float(base_row["Terminal Growth"]),
                forecast_years=forecast_years,
                net_debt=model_net_debt,
                shares_outstanding=model_shares,
            )
            st.dataframe(table.style.format("${:,.2f}"), use_container_width=True)

    valuation_discount = base_intrinsic_value / price - 1 if np.isfinite(base_intrinsic_value) and np.isfinite(price) and price > 0 else None
    score_result = calculate_quality_score(data.annual_metrics, info, valuation_discount)

    if base_result:
        export_bytes = make_export(
            ticker=ticker,
            company_name=company_name,
            price=price,
            intrinsic_value=base_intrinsic_value,
            buy_below=buy_below,
            score=score_result.total,
            assumptions=edited,
            score_details=score_result.details.assign(Formatted_Value=score_result.details.apply(format_metric_value, axis=1)),
        )
        st.download_button(
            "Download analysis CSV",
            data=export_bytes,
            file_name=f"{ticker}_fundamental_analysis.csv",
            mime="text/csv",
        )

with score_tab:
    if "valuation_discount" not in locals():
        valuation_discount = None
    score_result = calculate_quality_score(data.annual_metrics, info, valuation_discount)
    score_col, explanation_col = st.columns([1, 2])
    with score_col:
        st.metric("Fundamental score", f"{score_result.total:.0f}/100")
        st.subheader(score_result.label)
        st.progress(min(max(score_result.total / 100, 0), 1))
    with explanation_col:
        st.write(
            "This score combines revenue growth, margins, cash-flow consistency, returns, balance-sheet safety, dilution, and valuation. "
            "Missing data receives no points, so verify the company filing before making a decision."
        )

    score_display = score_result.details.copy()
    score_display["Value"] = score_display.apply(format_metric_value, axis=1)
    score_display["Points"] = score_display.apply(lambda row: f"{row['Score']:.1f} / {row['Max']}", axis=1)
    st.dataframe(score_display[["Category", "Value", "Points"]], hide_index=True, use_container_width=True)

    fig = px.bar(score_result.details, x="Category", y="Score", text="Score")
    fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), yaxis_title="Points", xaxis_title="")
    st.plotly_chart(fig, use_container_width=True)

with checklist_tab:
    st.subheader("Investment Thesis Checklist")
    checklist = {
        "I understand how the company makes money.": False,
        "Revenue and operating profit are sustainable rather than temporarily inflated.": False,
        "Free cash flow is positive and broadly supports reported earnings.": False,
        "Debt and interest obligations are manageable.": False,
        "The company has a durable competitive advantage or strong market position.": False,
        "Management allocates capital responsibly and limits dilution.": False,
        "My assumptions are conservative relative to the company's history and industry.": False,
        "The current price is below my margin-of-safety purchase price.": False,
        "I have written the risks that would invalidate my thesis.": False,
        "The planned position size fits my portfolio risk limits.": False,
    }
    checked = 0
    for index, item in enumerate(checklist):
        if st.checkbox(item, key=f"check_{index}"):
            checked += 1
    st.progress(checked / len(checklist))
    st.write(f"Completed **{checked} of {len(checklist)}** checks.")

    thesis = st.text_area(
        "Investment thesis",
        placeholder=(
            "I am considering this company because normalized FCFF should grow from ___ to ___, supported by ___. "
            "The major risks are ___. My intrinsic-value range is ___ to ___, and I will buy below ___."
        ),
        height=160,
    )
    if thesis:
        st.download_button(
            "Download thesis",
            data=thesis.encode("utf-8"),
            file_name=f"{ticker}_investment_thesis.txt",
            mime="text/plain",
        )

st.divider()
st.caption(
    "Educational tool only—not financial advice. Market data may be delayed or incomplete. Verify values against audited filings and understand that valuation is highly sensitive to assumptions."
)
