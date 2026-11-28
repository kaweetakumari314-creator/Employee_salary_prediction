"""Interactive salary dashboard for the San Francisco employee salaries data."""

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from scipy.sparse import hstack
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_FILE = Path(__file__).parent / "Salaries (6).csv"
MODEL_FILE = Path(__file__).parent / "salary_prediction_model.joblib"
NUMERIC_FEATURES = ["Year", "BasePay", "OvertimePay", "OtherPay"]
MODEL_FEATURES = ["Year", "JobTitle", "BasePay", "OvertimePay", "OtherPay"]

st.set_page_config(
    page_title="San Francisco Employee Salary Dashboard",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner="Loading and cleaning salary data…")
def load_and_clean_data(csv_path: str) -> pd.DataFrame:
    """Load the CSV and reproduce the cleaning sequence in the notebook."""
    data = pd.read_csv(csv_path)
    data = data.drop(columns=["Notes", "Status"], errors="ignore")

    if "Benefits" in data.columns:
        benefits_mode = data["Benefits"].mode(dropna=True)
        if not benefits_mode.empty:
            data["Benefits"] = data["Benefits"].fillna(benefits_mode.iloc[0])

    # Match the notebook: replace the text marker, coerce to numeric, then fill
    # missing values with each column's median.
    for column in ["BasePay", "OvertimePay", "OtherPay"]:
        if column in data.columns:
            data[column] = data[column].replace("Not Provided", np.nan)
            data[column] = pd.to_numeric(data[column], errors="coerce")
            median = data[column].median()
            if pd.notna(median):
                data[column] = data[column].fillna(median)

    required = ["Year", "JobTitle", "BasePay", "OvertimePay", "OtherPay", "TotalPay", "TotalPayBenefits"]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError("The CSV is missing required columns: " + ", ".join(missing))

    for column in ["Year", "TotalPay", "TotalPayBenefits"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    # The notebook removes records with negative pay in these five fields.
    clean = data.dropna(subset=required).copy()
    nonnegative_columns = ["BasePay", "OvertimePay", "OtherPay", "TotalPay", "TotalPayBenefits"]
    clean = clean.loc[(clean[nonnegative_columns] >= 0).all(axis=1)].copy()
    clean["JobTitle"] = clean["JobTitle"].astype(str).str.strip().str.lower()
    clean = clean.loc[clean["JobTitle"].ne("")].copy()
    return clean


def make_model_preprocessors(data: pd.DataFrame) -> tuple[Any, Any, Any, int]:
    """Recreate the notebook's exact split, encoder, and scaler for model use."""
    features = data[MODEL_FEATURES]
    target = data["TotalPay"]
    x_train, _, _, _ = train_test_split(features, target, test_size=0.2, random_state=42)

    # Use the same defaults as the notebook's OneHotEncoder and StandardScaler.
    encoder = OneHotEncoder(handle_unknown="ignore", drop="first")
    encoder.fit(x_train[["JobTitle"]])
    scaler = StandardScaler()
    scaler.fit(x_train[NUMERIC_FEATURES])
    expected_features = len(NUMERIC_FEATURES) + len(encoder.get_feature_names_out())
    return encoder, scaler, x_train, expected_features


def load_verified_model(data: pd.DataFrame) -> tuple[Any | None, Any | None, Any | None, str | None]:
    """Load the saved estimator only when the reconstructed input width matches."""
    if not MODEL_FILE.is_file():
        return None, None, None, "The saved model file was not found beside app.py."

    try:
        encoder, scaler, _, expected_features = make_model_preprocessors(data)
        model = joblib.load(MODEL_FILE)
        model_width = getattr(model, "n_features_in_", None)
        coefficient_width = np.asarray(getattr(model, "coef_", [])).size
        if model_width != expected_features or coefficient_width != expected_features:
            return None, None, None, (
                "The saved model's input width does not match the preprocessing rebuilt "
                "from this CSV, so predictions are disabled."
            )
        if not hasattr(model, "predict"):
            return None, None, None, "The saved file does not contain a usable prediction model."
        return model, encoder, scaler, None
    except Exception as exc:  # Model availability must not prevent data analysis.
        return None, None, None, f"The saved model or its preprocessing could not be verified ({exc})."


def format_currency(value: float) -> str:
    return f"${value:,.2f}"


def render_overview(data: pd.DataFrame) -> None:
    st.subheader("Dataset Overview")
    st.caption("Overview for the employees selected with the sidebar filters.")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total employees", f"{len(data):,}")
    col2.metric("Average salary (BasePay)", format_currency(data["BasePay"].mean()))
    col3.metric("Maximum salary (TotalPay)", format_currency(data["TotalPay"].max()))
    col4.metric("Average TotalPay", format_currency(data["TotalPay"].mean()))


def render_salary_analysis(data: pd.DataFrame) -> None:
    st.subheader("Salary Analysis")
    left, right = st.columns(2)

    with left:
        histogram = px.histogram(
            data, x="TotalPay", nbins=45, marginal="box",
            title="Distribution of TotalPay", labels={"TotalPay": "Total pay ($)"},
            color_discrete_sequence=["#4F46E5"],
        )
        histogram.update_layout(bargap=0.06, yaxis_title="Employees")
        st.plotly_chart(histogram, use_container_width=True)

    with right:
        yearly = data.groupby("Year", as_index=False)["TotalPay"].mean().sort_values("Year")
        year_chart = px.line(
            yearly, x="Year", y="TotalPay", markers=True,
            title="Average TotalPay by year", labels={"TotalPay": "Average TotalPay ($)"},
            color_discrete_sequence=["#0F766E"],
        )
        year_chart.update_layout(yaxis_tickprefix="$", yaxis_tickformat=",")
        st.plotly_chart(year_chart, use_container_width=True)

    stats = data["TotalPay"].describe().rename({
        "count": "Employees", "mean": "Mean", "std": "Standard deviation",
        "min": "Minimum", "25%": "25th percentile", "50%": "Median",
        "75%": "75th percentile", "max": "Maximum",
    }).to_frame("TotalPay ($)")
    stats["TotalPay ($)"] = stats["TotalPay ($)"].map(lambda value: f"${value:,.2f}")
    st.markdown("**Salary statistics (TotalPay)**")
    st.dataframe(stats, use_container_width=True)


def render_job_analysis(data: pd.DataFrame) -> None:
    st.subheader("Job Analysis")
    left, right = st.columns(2)
    top_jobs = data["JobTitle"].value_counts().head(10).sort_values()
    with left:
        counts = top_jobs.rename_axis("Job title").reset_index(name="Employees")
        counts["Job title"] = counts["Job title"].str.title()
        chart = px.bar(
            counts, x="Employees", y="Job title", orientation="h",
            title="Top 10 job titles by employee count",
            color="Employees", color_continuous_scale="Teal",
        )
        chart.update_layout(coloraxis_showscale=False, yaxis_title="")
        st.plotly_chart(chart, use_container_width=True)

    with right:
        averages = (data.groupby("JobTitle", as_index=False)["TotalPay"].mean()
                    .sort_values("TotalPay", ascending=False).head(10).sort_values("TotalPay"))
        averages["JobTitle"] = averages["JobTitle"].str.title()
        chart = px.bar(
            averages, x="TotalPay", y="JobTitle", orientation="h",
            title="10 highest average TotalPay by job title",
            labels={"TotalPay": "Average TotalPay ($)", "JobTitle": "Job title"},
            color="TotalPay", color_continuous_scale="Blues",
        )
        chart.update_layout(coloraxis_showscale=False, xaxis_tickprefix="$", xaxis_tickformat=",")
        st.plotly_chart(chart, use_container_width=True)


def render_model_performance() -> None:
    st.subheader("Model Performance")
    st.info("These are previously recorded test-set results from your notebook. They are not recalculated by this dashboard.")
    col1, col2, col3 = st.columns(3)
    col1.metric("MAE", "$544.41")
    col2.metric("RMSE", "$4,041.10")
    col3.metric("R²", "0.9936")


def render_prediction(data: pd.DataFrame, model: Any | None, encoder: Any | None, scaler: Any | None, error: str | None) -> None:
    st.subheader("Salary Prediction")
    st.caption("Estimate TotalPay using the saved linear regression model and the notebook's reconstructed input preprocessing.")
    if model is None:
        st.warning(error or "The saved model could not be verified. Prediction is unavailable.")
        return

    years = sorted(data["Year"].dropna().unique().tolist())
    titles = sorted(data["JobTitle"].dropna().unique().tolist())
    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        year = col1.selectbox("Year", years, index=len(years) - 1)
        title = col2.selectbox("Job title", titles, format_func=str.title)
        col3, col4, col5 = st.columns(3)
        base_pay = col3.number_input("BasePay ($)", min_value=0.0, value=60000.0, step=1000.0)
        overtime_pay = col4.number_input("OvertimePay ($)", min_value=0.0, value=0.0, step=500.0)
        other_pay = col5.number_input("OtherPay ($)", min_value=0.0, value=0.0, step=500.0)
        submitted = st.form_submit_button("Estimate TotalPay", type="primary")

    if submitted:
        raw = pd.DataFrame([{
            "Year": year, "JobTitle": title, "BasePay": base_pay,
            "OvertimePay": overtime_pay, "OtherPay": other_pay,
        }])
        encoded = encoder.transform(raw[["JobTitle"]])
        scaled = scaler.transform(raw[NUMERIC_FEATURES])
        prediction = float(model.predict(hstack([scaled, encoded]))[0])
        st.success(f"Estimated TotalPay: {format_currency(prediction)}")


def main() -> None:
    st.title("💼 San Francisco Employee Salary Dashboard")
    st.markdown("Explore employee pay patterns and estimate TotalPay with your saved regression model.")
    try:
        data = load_and_clean_data(str(DATA_FILE))
    except Exception as exc:
        st.error(f"Could not load the dataset: {exc}")
        st.stop()

    st.sidebar.header("Dashboard filters")
    st.sidebar.caption("Filters apply to the overview and analysis charts.")
    available_years = sorted(data["Year"].dropna().unique().tolist())
    selected_years = st.sidebar.multiselect("Year", available_years, default=available_years)
    available_titles = sorted(data["JobTitle"].dropna().unique().tolist())
    selected_titles = st.sidebar.multiselect(
        "Job title", available_titles, default=available_titles,
        format_func=str.title,
    )
    filtered = data.loc[data["Year"].isin(selected_years) & data["JobTitle"].isin(selected_titles)]

    if filtered.empty:
        st.warning("No employees match the selected filters. Choose at least one year and job title.")
    else:
        render_overview(filtered)
        st.divider()
        render_salary_analysis(filtered)
        st.divider()
        render_job_analysis(filtered)

    st.divider()
    render_model_performance()
    st.divider()
    model, encoder, scaler, model_error = load_verified_model(data)
    render_prediction(data, model, encoder, scaler, model_error)
    st.caption(f"Showing {len(filtered):,} of {len(data):,} cleaned employees for the current filters.")


if __name__ == "__main__":
    main()
