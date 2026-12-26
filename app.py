import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sqlalchemy import create_engine, inspect

# ============================================================
# MEDMETRICS v3 — UNIVERSAL DATA + PREDICTIVE REVENUE INTELLIGENCE
# Forecasts are indicative statistical estimates, not guarantees.
# Disease-driven forecasts require a separate disease-data source.
# ============================================================

st.set_page_config(
    page_title="MedMetrics | Predictive Revenue Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
/* Main dashboard */
.stApp {
    background: #f4f7fb;
    color: #1e293b;
}

/* Main headings */
h1, h2, h3, h4, h5, h6 {
    color: #142d49 !important;
}

/* Main body text */
.stApp p,
.stApp label,
.stApp .stMarkdown {
    color: #334155;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #10243b;
}

/* Sidebar headings and normal text */
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] h4,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span {
    color: #f7f9fc !important;
}

/* Sidebar radio buttons */
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    color: #f7f9fc !important;
}

/* File uploader */
[data-testid="stSidebar"] [data-testid="stFileUploader"] {
    background: #ffffff !important;
    border-radius: 12px;
    padding: 12px;
}

[data-testid="stSidebar"] [data-testid="stFileUploader"] * {
    color: #1e293b !important;
}

/* Upload button */
[data-testid="stSidebar"] [data-testid="stFileUploader"] button {
    background: #ffffff !important;
    color: #1e293b !important;
    border: 1px solid #cbd5e1 !important;
}

/* KPI cards */
[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #e5eaf1;
    border-radius: 12px;
    padding: 16px;
}

[data-testid="stMetricLabel"] {
    color: #64748b !important;
}

[data-testid="stMetricValue"] {
    color: #142d49 !important;
}

/* Charts */
div[data-testid="stPlotlyChart"] {
    background: #ffffff;
    border: 1px solid #e5eaf1;
    border-radius: 12px;
    padding: 8px;
}

/* Data tables */
div[data-testid="stDataFrame"] {
    background: #ffffff;
    border-radius: 10px;
}

/* Info messages */
[data-testid="stAlert"] {
    color: #1e293b;
}
</style>
""", unsafe_allow_html=True)

# --------------------------- HELPERS ---------------------------

def guess_column(cols, keywords):
    for col in cols:
        normalized = str(col).lower().replace("_", " ").replace("-", " ")
        if any(word in normalized for word in keywords):
            return col
    return None


def detect_numeric_columns(frame):
    found = []
    for col in frame.columns:
        values = pd.to_numeric(frame[col], errors="coerce")
        if values.notna().sum() > 0:
            found.append(col)
    return found


def detect_date_columns(frame):
    found = []
    for col in frame.columns:
        parsed = pd.to_datetime(frame[col], errors="coerce")
        if parsed.notna().sum() >= max(2, int(len(frame) * 0.6)):
            found.append(col)
    return found


def chart_style(fig, height=390):
    fig.update_layout(
        height=height,
        autosize=False,
        margin=dict(l=35, r=25, t=55, b=45),
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family="Arial", color="#26384d"),
        hovermode="x unified",
        legend_title_text="",
    )
    fig.update_xaxes(showgrid=False, automargin=True)
    fig.update_yaxes(gridcolor="#edf1f6", automargin=True)
    return fig


def show_chart(fig, key, height=390):
    chart_style(fig, height)
    st.plotly_chart(
        fig,
        use_container_width=True,
        config={"responsive": False, "displayModeBar": False},
        key=key,
    )


def money(value):
    return f"{value:,.2f}"


def make_monthly(frame, date_col, value_col):
    work = frame[[date_col, value_col]].dropna().copy()
    if work.empty:
        return pd.DataFrame(columns=["month", "value"])
    work["month"] = work[date_col].dt.to_period("M").dt.to_timestamp()
    result = work.groupby("month", as_index=False)[value_col].sum()
    return result.rename(columns={value_col: "value"}).sort_values("month")


def forecast_monthly(monthly, horizon=3):
    """
    OLS trend + month-of-year seasonal effects.
    For short histories, uses a trend-only model.
    Returns point forecasts and approximate 95% residual intervals.
    """
    history = monthly.dropna(subset=["value"]).copy().sort_values("month")
    history = history.groupby("month", as_index=False)["value"].sum()

    if len(history) < 4:
        return None, "At least 4 months of history are needed for a basic forecast."

    # Fill missing calendar months with zero so the timeline is continuous.
    full_index = pd.date_range(
        history["month"].min(), history["month"].max(), freq="MS"
    )
    history = (
        history.set_index("month")
        .reindex(full_index, fill_value=0)
        .rename_axis("month")
        .reset_index()
    )

    y = history["value"].astype(float).to_numpy()
    t = np.arange(len(y), dtype=float)

    # Seasonal effects are only fitted with at least 18 monthly observations.
    use_seasonality = len(y) >= 18
    columns = [np.ones(len(y)), t]
    future_t = np.arange(len(y), len(y) + horizon, dtype=float)
    future_columns = [np.ones(horizon), future_t]

    if use_seasonality:
        months = history["month"].dt.month.to_numpy()
        future_months = pd.date_range(
            history["month"].max() + pd.offsets.MonthBegin(1),
            periods=horizon,
            freq="MS",
        ).month.to_numpy()

        # Month 1 is the reference category; months 2–12 get dummy variables.
        for month_num in range(2, 13):
            columns.append((months == month_num).astype(float))
            future_columns.append((future_months == month_num).astype(float))

    X = np.column_stack(columns)
    X_future = np.column_stack(future_columns)

    try:
        coefficients, *_ = np.linalg.lstsq(X, y, rcond=None)
        fitted = X @ coefficients
        predictions = X_future @ coefficients
    except Exception:
        return None, "The forecast model could not be fitted to this data."

    residuals = y - fitted
    degrees = max(1, len(y) - X.shape[1])
    residual_std = float(np.sqrt(np.sum(residuals ** 2) / degrees))

    # Approximate residual interval; clamp lower bound to zero for revenue.
    lower = np.maximum(0, predictions - 1.96 * residual_std)
    upper = np.maximum(lower, predictions + 1.96 * residual_std)

    future_dates = pd.date_range(
        history["month"].max() + pd.offsets.MonthBegin(1),
        periods=horizon,
        freq="MS",
    )

    forecast = pd.DataFrame({
        "month": future_dates,
        "forecast": np.maximum(0, predictions),
        "lower": lower,
        "upper": upper,
    })

    note = (
        "Trend + month-of-year seasonality"
        if use_seasonality
        else "Trend-only estimate; at least 18 months are recommended to model seasonality."
    )
    return forecast, note


def add_filters(frame, dimension_cols):
    filtered = frame.copy()
    st.sidebar.markdown("### Filters")
    for col in dimension_cols:
        values = sorted(filtered[col].dropna().astype(str).unique().tolist())
        chosen = st.sidebar.multiselect(
            f"{col}", values, default=values, key=f"filter_{col}"
        )
        filtered = filtered[filtered[col].astype(str).isin(chosen)]
    return filtered


# --------------------------- SIDEBAR: DATA SOURCE ---------------------------

st.sidebar.markdown("## 📊 MedMetrics")
st.sidebar.caption("Predictive Revenue Intelligence")
st.sidebar.divider()

source_type = st.sidebar.radio(
    "Connect data",
    ["Excel / CSV", "SQL database"],
)

raw = None
source_label = ""

if source_type == "Excel / CSV":
    uploaded = st.sidebar.file_uploader(
        "Upload business data", type=["xlsx", "xls", "csv"]
    )
    if uploaded is not None:
        source_label = uploaded.name
        if uploaded.name.lower().endswith(".csv"):
            raw = pd.read_csv(uploaded)
        else:
            book = pd.ExcelFile(uploaded)
            sheet = st.sidebar.selectbox("Worksheet", book.sheet_names)
            raw = pd.read_excel(uploaded, sheet_name=sheet)
else:
    st.sidebar.caption("Use a SQLAlchemy connection URL. Keep credentials private.")
    db_url = st.sidebar.text_input(
        "Database URL",
        type="password",
        placeholder="postgresql+psycopg2://user:password@host:5432/database",
    )
    if db_url:
        try:
            engine = create_engine(db_url, pool_pre_ping=True)
            table_names = inspect(engine).get_table_names()
            if table_names:
                table = st.sidebar.selectbox("Table", table_names)
                raw = pd.read_sql_table(table, engine)
                source_label = f"Database table: {table}"
            else:
                st.sidebar.warning("No accessible tables found.")
        except Exception as exc:
            st.sidebar.error(f"Database connection failed: {exc}")

if raw is None:
    st.markdown('<p class="mm-title">Revenue intelligence, made practical.</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="mm-sub">Connect a spreadsheet or SQL table. MedMetrics inspects the schema, lets you map business fields, and builds analytics and forecasts.</p>',
        unsafe_allow_html=True,
    )
    st.info("Start by uploading an Excel/CSV file or connecting a supported SQL database.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Input", "Excel / CSV")
    c2.metric("Database layer", "SQLAlchemy")
    c3.metric("Analytics", "Dynamic mapping")
    st.stop()

raw.columns = [str(c).strip() for c in raw.columns]
raw = raw.loc[:, ~raw.columns.duplicated()].dropna(how="all").copy()
if raw.empty:
    st.error("The selected source has no usable rows.")
    st.stop()

all_cols = list(raw.columns)
numeric_cols = detect_numeric_columns(raw)
date_cols = detect_date_columns(raw)

if not numeric_cols:
    st.error("No numeric columns were detected. Check that your file contains a numeric sales or value field.")
    st.stop()

dimension_cols = [c for c in all_cols if c not in numeric_cols and c not in date_cols]

# --------------------------- FIELD MAPPING ---------------------------

st.sidebar.divider()
st.sidebar.markdown("### Field mapping")
st.sidebar.caption("Automatic suggestions are based on column names and values. Confirm them.")

date_guess = guess_column(date_cols, ["date", "month", "period", "time", "year"])
value_guess = guess_column(
    numeric_cols,
    ["revenue", "sales", "amount", "value", "turnover", "income", "net"]
)
if value_guess is None:
    value_guess = numeric_cols[0]

country_guess = guess_column(dimension_cols, ["country", "market", "nation", "territory"])
product_guess = guess_column(dimension_cols, ["product", "medicine", "item", "sku", "brand"])
area_guess = guess_column(dimension_cols, ["area", "region", "zone", "district", "province"])

def select_mapping(label, options, guess=None, optional=False):
    choices = (["Not mapped"] if optional else []) + options
    if not choices:
        st.sidebar.caption(f"No candidate columns for {label}.")
        return None
    default = guess if guess in options else (None if optional else options[0])
    index = choices.index(default) if default in choices else 0
    result = st.sidebar.selectbox(label, choices, index=index, key=f"map_{label}")
    return None if result == "Not mapped" else result

date_col = select_mapping("Date / month", date_cols, date_guess, optional=True)
value_col = select_mapping("Revenue / sales value", numeric_cols, value_guess)
country_col = select_mapping("Country / market", dimension_cols, country_guess, optional=True)
area_col = select_mapping("Area / region", dimension_cols, area_guess, optional=True)
product_col = select_mapping("Product", dimension_cols, product_guess, optional=True)

# Allow users to select another grouping field for opportunities.
other_dimensions = [c for c in dimension_cols if c not in [country_col, area_col, product_col]]

# --------------------------- NORMALISE ---------------------------

data = raw.copy()
data[value_col] = pd.to_numeric(data[value_col], errors="coerce")
if date_col:
    data[date_col] = pd.to_datetime(data[date_col], errors="coerce")
data = data.dropna(subset=[value_col])

if data.empty:
    st.error("The selected value column contains no numeric values.")
    st.stop()

filter_dims = [c for c in [country_col, area_col, product_col] if c]
data = add_filters(data, filter_dims)

if data.empty:
    st.warning("No records match the selected filters.")
    st.stop()

# --------------------------- NAVIGATION ---------------------------

st.sidebar.divider()
page = st.sidebar.radio(
    "Workspace",
    [
        "Executive overview",
        "Market forecasting",
        "Growth opportunities",
        "Market alerts",
        "Product intelligence",
        "Data explorer",
    ],
)

st.markdown('<p class="mm-title">MedMetrics</p>', unsafe_allow_html=True)
st.markdown(
    f'<p class="mm-sub">Predictive Revenue Intelligence · {source_label} · {len(data):,} filtered records</p>',
    unsafe_allow_html=True,
)
st.info(
    "Prototype using the connected dataset. Forecasts and opportunity signals are estimates from historical data, not guaranteed outcomes."
)

total_value = float(data[value_col].sum())
average_value = float(data[value_col].mean())
record_count = len(data)
market_count = data[country_col].nunique() if country_col else None

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total sales value", money(total_value))
k2.metric("Average record value", money(average_value))
k3.metric("Records analysed", f"{record_count:,}")
k4.metric("Markets", f"{market_count:,}" if market_count is not None else "Not mapped")


# --------------------------- EXECUTIVE OVERVIEW ---------------------------

if page == "Executive overview":
    st.subheader("Executive overview")
    left, right = st.columns(2)

    with left:
        st.markdown("#### Sales trend")
        if date_col:
            monthly = make_monthly(data, date_col, value_col)
            if not monthly.empty:
                fig = px.area(monthly, x="month", y="value")
                fig.update_traces(line=dict(width=3), fill="tozeroy")
                show_chart(fig, "overview_sales_trend")
            else:
                st.warning("No valid dates were found.")
        else:
            st.warning("Map a date column to view sales trends.")

    with right:
        st.markdown("#### Performance by dimension")
        possible = [c for c in [country_col, area_col, product_col] if c]
        if possible:
            group_col = st.selectbox("Break down by", possible, key="overview_group")
            grouped = (
                data.groupby(group_col)[value_col].sum()
                .sort_values(ascending=False).head(12).reset_index()
            )
            fig = px.bar(grouped, x=group_col, y=value_col, color=value_col, color_continuous_scale="Blues")
            show_chart(fig, "overview_dimension")
        else:
            st.info("Map a country, area or product column to show breakdowns.")

    if country_col:
        st.markdown("#### Top markets")
        top = data.groupby(country_col)[value_col].sum().sort_values(ascending=False).head(10).reset_index()
        st.dataframe(top, use_container_width=True, hide_index=True)


# --------------------------- FORECASTING ---------------------------

elif page == "Market forecasting":
    st.subheader("📈 Market forecasting")
    st.write("Estimate the next three months from historical monthly sales.")

    if not date_col:
        st.warning("Forecasting requires a mapped date/month column.")
        st.stop()

    monthly = make_monthly(data, date_col, value_col)
    forecast, model_note = forecast_monthly(monthly, horizon=3)

    if forecast is None:
        st.warning(model_note)
        st.info("Upload or connect at least four months of dated sales history.")
        st.stop()

    st.caption(f"Model: {model_note}")
    last_actual = monthly["value"].iloc[-1]
    next_value = forecast["forecast"].iloc[0]
    change = ((next_value - last_actual) / abs(last_actual) * 100) if last_actual != 0 else np.nan

    f1, f2, f3 = st.columns(3)
    f1.metric("Next month estimate", money(next_value))
    f2.metric("Change vs latest month", f"{change:+.1f}%" if pd.notna(change) else "N/A")
    f3.metric("Forecast horizon", "3 months")

    history_plot = monthly.tail(24).copy()
    history_plot["type"] = "Actual"
    future_plot = forecast[["month", "forecast"]].rename(columns={"forecast": "value"})
    future_plot["type"] = "Forecast"

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=history_plot["month"], y=history_plot["value"],
        mode="lines+markers", name="Actual",
        line=dict(width=3, color="#2463a6")
    ))
    fig.add_trace(go.Scatter(
        x=future_plot["month"], y=future_plot["value"],
        mode="lines+markers", name="Forecast",
        line=dict(width=3, dash="dash", color="#16a36a")
    ))
    fig.add_trace(go.Scatter(
        x=forecast["month"], y=forecast["upper"],
        mode="lines", line=dict(width=0), showlegend=False,
        hoverinfo="skip"
    ))
    fig.add_trace(go.Scatter(
        x=forecast["month"], y=forecast["lower"],
        mode="lines", line=dict(width=0), fill="tonexty",
        fillcolor="rgba(22,163,106,0.14)", name="Approx. range"
    ))
    show_chart(fig, "forecast_chart", height=440)

    st.markdown("#### Forecast table")
    forecast_display = forecast.copy()
    forecast_display.columns = ["Month", "Estimated value", "Lower estimate", "Upper estimate"]
    st.dataframe(forecast_display, use_container_width=True, hide_index=True)

    st.caption(
        "The shaded range is an approximate residual-based interval, not a guaranteed confidence interval. "
        "The model does not know about future promotions, supply constraints, price changes, outbreaks or policy changes."
    )

    # Segment forecasts are calculated independently where sufficient history exists.
    segment_col = country_col or area_col
    if segment_col:
        st.markdown(f"#### Forecast by {segment_col}")
        segment_rows = []
        for segment, subset in data.groupby(segment_col):
            segment_monthly = make_monthly(subset, date_col, value_col)
            segment_forecast, _ = forecast_monthly(segment_monthly, horizon=3)
            if segment_forecast is not None:
                segment_rows.append({
                    segment_col: segment,
                    "Next month estimate": segment_forecast.iloc[0]["forecast"],
                    "History months": len(segment_monthly),
                })
        if segment_rows:
            segment_df = pd.DataFrame(segment_rows).sort_values(
                "Next month estimate", ascending=False
            )
            st.dataframe(segment_df, use_container_width=True, hide_index=True)
        else:
            st.info("No market has enough history for a separate forecast.")


# --------------------------- GROWTH OPPORTUNITIES ---------------------------

elif page == "Growth opportunities":
    st.subheader("🎯 Growth opportunities")
    st.write(
        "Find segments whose latest three months grew compared with the preceding three months. "
        "This is a historical growth signal, not proof of future demand."
    )

    if not date_col:
        st.warning("Opportunity analysis requires a mapped date/month column.")
        st.stop()

    opportunity_dimensions = [c for c in [country_col, area_col, product_col] if c]
    if not opportunity_dimensions:
        opportunity_dimensions = other_dimensions

    if not opportunity_dimensions:
        st.warning("Map at least one category such as country, area or product.")
        st.stop()

    chosen_dim = st.selectbox(
        "Find opportunities by",
        opportunity_dimensions,
        key="opportunity_dimension",
    )

    work = data.dropna(subset=[date_col]).copy()
    work["_month"] = work[date_col].dt.to_period("M").dt.to_timestamp()
    monthly_segments = (
        work.groupby([chosen_dim, "_month"])[value_col]
        .sum().reset_index()
    )

    all_months = sorted(monthly_segments["_month"].unique())
    if len(all_months) < 6:
        st.warning("At least six months of history are needed for this three-month comparison.")
        st.stop()

    latest_three = all_months[-3:]
    previous_three = all_months[-6:-3]

    current = (
        monthly_segments[monthly_segments["_month"].isin(latest_three)]
        .groupby(chosen_dim)[value_col].sum().rename("Latest 3 months")
    )
    previous = (
        monthly_segments[monthly_segments["_month"].isin(previous_three)]
        .groupby(chosen_dim)[value_col].sum().rename("Previous 3 months")
    )

    opportunities = pd.concat([previous, current], axis=1).fillna(0).reset_index()
    opportunities["Growth (%)"] = np.where(
        opportunities["Previous 3 months"] > 0,
        (
            (opportunities["Latest 3 months"] - opportunities["Previous 3 months"])
            / opportunities["Previous 3 months"]
        ) * 100,
        np.nan,
    )
    opportunities["Absolute change"] = (
        opportunities["Latest 3 months"] - opportunities["Previous 3 months"]
    )

    # Positive growth and positive absolute change are required.
    winners = opportunities[
        (opportunities["Growth (%)"] > 0)
        & (opportunities["Absolute change"] > 0)
    ].sort_values("Growth (%)", ascending=False)

    if winners.empty:
        st.info("No positive-growth opportunities were identified in this comparison.")
    else:
        best = winners.iloc[0]
        o1, o2, o3 = st.columns(3)
        o1.metric("Leading growth segment", str(best[chosen_dim]))
        o2.metric("Growth over prior period", f"{best['Growth (%)']:.1f}%")
        o3.metric("Value increase", money(best["Absolute change"]))

        fig = px.bar(
            winners.head(15),
            x=chosen_dim,
            y="Growth (%)",
            color="Growth (%)",
            color_continuous_scale="Teal",
        )
        show_chart(fig, "opportunity_growth")

        st.dataframe(
            opportunities.sort_values("Growth (%)", ascending=False),
            use_container_width=True,
            hide_index=True,
        )

    st.caption(
        f"Comparison: {pd.Timestamp(previous_three[0]).strftime('%b %Y')}–"
        f"{pd.Timestamp(previous_three[-1]).strftime('%b %Y')} versus "
        f"{pd.Timestamp(latest_three[0]).strftime('%b %Y')}–"
        f"{pd.Timestamp(latest_three[-1]).strftime('%b %Y')}. "
        "A growth signal is not automatically a profitable or actionable opportunity."
    )


# --------------------------- MARKET ALERTS ---------------------------

elif page == "Market alerts":
    st.subheader("🚨 Market alerts")
    if not date_col or not country_col:
        st.warning("Map both date and country/market columns to calculate market alerts.")
        st.stop()

    work = data.dropna(subset=[date_col, country_col]).copy()
    work["_month"] = work[date_col].dt.to_period("M").dt.to_timestamp()
    monthly = work.groupby([country_col, "_month"])[value_col].sum().reset_index()
    periods = sorted(monthly["_month"].unique())

    if len(periods) < 2:
        st.info("At least two months of data are required.")
        st.stop()

    previous_month, latest_month = periods[-2], periods[-1]
    previous = monthly[monthly["_month"] == previous_month][[country_col, value_col]].rename(columns={value_col: "Previous"})
    latest = monthly[monthly["_month"] == latest_month][[country_col, value_col]].rename(columns={value_col: "Latest"})
    comparison = previous.merge(latest, on=country_col, how="outer").fillna(0)
    comparison["Change (%)"] = np.where(
        comparison["Previous"] > 0,
        (comparison["Latest"] - comparison["Previous"]) / comparison["Previous"] * 100,
        np.nan,
    )
    declines = comparison[comparison["Change (%)"] <= -10].sort_values("Change (%)")

    st.caption(
        f"Latest month comparison: {pd.Timestamp(previous_month).strftime('%b %Y')} "
        f"to {pd.Timestamp(latest_month).strftime('%b %Y')}."
    )
    if declines.empty:
        st.success("No market with a comparable previous value declined by 10% or more.")
    else:
        st.error(f"{len(declines)} market(s) declined by at least 10%.")
        st.dataframe(declines, use_container_width=True, hide_index=True)


# --------------------------- PRODUCT INTELLIGENCE ---------------------------

elif page == "Product intelligence":
    st.subheader("📦 Product intelligence")
    if not product_col:
        st.warning("Map a product column to use product intelligence.")
        st.stop()

    products = data.groupby(product_col)[value_col].sum().sort_values(ascending=False).reset_index()
    fig = px.bar(products.head(20), x=product_col, y=value_col, color=value_col, color_continuous_scale="Blues")
    show_chart(fig, "product_intelligence")
    st.dataframe(products, use_container_width=True, hide_index=True)

    if date_col:
        st.markdown("#### Product sales trends")
        monthly_product = data.dropna(subset=[date_col]).copy()
        monthly_product["_month"] = monthly_product[date_col].dt.to_period("M").dt.to_timestamp()
        trend = monthly_product.groupby(["_month", product_col])[value_col].sum().reset_index()
        fig = px.line(trend, x="_month", y=value_col, color=product_col)
        show_chart(fig, "product_trends")


# --------------------------- DATA EXPLORER ---------------------------

elif page == "Data explorer":
    st.subheader("🗂️ Data explorer")
    st.write("Inspect the uploaded data and the fields selected for analysis.")
    schema = pd.DataFrame({
        "Column": raw.columns,
        "Data type": raw.dtypes.astype(str).values,
        "Non-empty values": raw.notna().sum().values,
        "Example value": [
            str(raw[c].dropna().iloc[0]) if raw[c].notna().any() else "Empty"
            for c in raw.columns
        ],
    })
    st.dataframe(schema, use_container_width=True, hide_index=True)

    st.markdown("#### Current field mapping")
    mapping = pd.DataFrame([
        {"Business meaning": "Date / month", "Selected column": date_col or "Not mapped"},
        {"Business meaning": "Revenue / sales value", "Selected column": value_col or "Not mapped"},
        {"Business meaning": "Country / market", "Selected column": country_col or "Not mapped"},
        {"Business meaning": "Area / region", "Selected column": area_col or "Not mapped"},
        {"Business meaning": "Product", "Selected column": product_col or "Not mapped"},
    ])
    st.dataframe(mapping, use_container_width=True, hide_index=True)

    st.markdown("#### Records")
    st.dataframe(data, use_container_width=True, hide_index=True)
    st.download_button(
        "Download filtered data as CSV",
        data.to_csv(index=False).encode("utf-8"),
        "medmetrics_filtered_data.csv",
        "text/csv",
    )


# --------------------------- DISEASE DATA NOTE ---------------------------

st.divider()
st.caption(
    "MedMetrics prototype. Forecasts use historical sales only. "
    "Disease-related demand scenarios are not enabled until a separate, validated disease-data source is connected. "
    "Do not use demo forecasts as medical, supply-chain or investment decisions."
)
