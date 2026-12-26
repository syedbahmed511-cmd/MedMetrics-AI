# MedMetrics AI – Predictive Revenue Intelligence

**An AI-powered revenue intelligence dashboard designed to transform raw sales data into actionable business insights.**

MedMetrics AI is a data-driven dashboard built with Python and Streamlit. It helps businesses explore sales performance, identify market growth opportunities, monitor declining markets, and generate indicative sales forecasts from historical data.

The prototype is designed with flexible data ingestion, allowing users to analyse datasets with different column names rather than relying on one fixed spreadsheet structure.

## Key Features

### 1. Universal Data Ingestion
- Upload Excel (`.xlsx`, `.xls`) and CSV files.
- Connect to supported SQL databases through SQLAlchemy.
- Automatically suggest relevant columns.
- Manually map date, revenue, country, area, and product fields.
- Analyse different datasets without requiring identical column names.

### 2. Executive Overview
- Total sales value.
- Average record value.
- Number of records analysed.
- Number of markets.
- Monthly sales trends.
- Performance breakdown by market, area, or product.

### 3. Market Forecasting
- Generate indicative three-month sales forecasts.
- Analyse historical monthly sales trends.
- Use seasonal modelling when sufficient historical data is available.
- Display forecast estimates and approximate ranges.

### 4. Growth Opportunities
- Compare recent market performance against previous periods.
- Identify countries, areas, and products showing historical growth.
- Highlight potential business opportunities based on sales trends.

### 5. Market Alerts
- Detect significant month-over-month declines.
- Highlight markets requiring further investigation.
- Apply a configurable decline threshold in the analysis logic.

### 6. Product Intelligence
- Compare product sales performance.
- Identify leading products.
- Explore product-level sales trends.

### 7. Data Explorer
- Inspect uploaded datasets.
- Review detected column mappings.
- Explore filtered records.
- Export filtered data as CSV.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive dashboard |
| Pandas | Data processing and transformation |
| NumPy | Numerical operations |
| Plotly | Interactive charts and visualisations |
| SQLAlchemy | Database connectivity |
| PostgreSQL / MySQL | Supported database options through compatible drivers |

## Project Structure

```text
MedMetrics Dashboard/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
└── .streamlit/
    └── config.toml
```

## Installation and Setup

### Prerequisites
- Python 3.10 or later recommended.
- pip package manager.
- Git.
- A supported Excel, CSV, or SQL database source.

### 1. Clone the Repository

```bash
git clone https://github.com/syedbahmed511-cmd/MedMetrics-AI.git
cd MedMetrics-AI
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Dashboard

```bash
streamlit run app.py
```

The application will open in your browser.

## How to Use

1. Launch MedMetrics AI.
2. Select your preferred data source.
3. Upload a CSV or Excel dataset, or connect a supported SQL database.
4. Review the automatically suggested column mappings.
5. Confirm the relevant date, sales, country, area, and product fields.
6. Explore the dashboard using the sidebar navigation.
7. Review forecasts, growth signals, and market alerts.

## Forecasting and Analytical Limitations

- Forecasts are estimates derived from historical sales data, not guaranteed outcomes.
- Seasonal forecasting requires sufficient historical observations.
- Growth opportunities represent historical performance signals, not confirmed future demand or profitability.
- Disease-driven demand forecasting requires a separate, validated disease-surveillance data source and is not currently implemented.
- Database connectivity currently analyses a selected table; complex multi-table joins require additional implementation.
- Automatic column detection provides suggestions that should be reviewed before analysis.

## Data Privacy

MedMetrics AI is designed to analyse business datasets locally within the application environment.

Users should ensure that sensitive information and database credentials are protected. Do not commit private credentials, API keys, or confidential business datasets to public repositories.

## Current Project Status

**Prototype – Active Development**

The current version focuses on universal data ingestion, sales analytics, market forecasting, growth opportunity identification, and market alerts.

Future development possibilities include:

- AI-generated executive summaries.
- Natural-language querying (Ask Your Data).
- Automated data ingestion through webhooks and scheduled workflows.
- ERP and direct sales database integration.
- Disease-data-driven demand scenarios.
- Advanced forecasting and product-mix recommendations.

## Disclaimer

MedMetrics AI is a business intelligence prototype. Its outputs are intended for analytical demonstration and decision-support exploration. They should be validated against reliable business data before being used in operational decisions.

---

**Developed as an AI-powered revenue intelligence project.**
