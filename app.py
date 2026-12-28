from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="Customer Segmentation Studio",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Mall_Customers.csv"
MODEL_PATH = BASE_DIR / "customers.pkl"
FEATURES = ["Annual Income (k$)", "Spending Score (1-100)"]
REQUIRED_COLUMNS = [
    "CustomerID",
    "Genre",
    "Age",
    *FEATURES,
]

SEGMENT_INFO = {
    0: ("Balanced", "Customers with moderate income and spending."),
    1: ("Affluent enthusiasts", "High-income customers with high spending."),
    2: ("Emerging enthusiasts", "Lower-income customers with high spending."),
    3: ("Affluent cautious", "High-income customers with lower spending."),
    4: ("Budget-conscious", "Lower-income customers with lower spending."),
}


@st.cache_data
def load_customers(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_resource
def load_model(path: str):
    return joblib.load(path)


def segment_name(cluster: int) -> str:
    return SEGMENT_INFO.get(cluster, (f"Cluster {cluster}", ""))[0]


st.markdown(
    """
    <style>
    .stApp {
        background: #f5f7fb;
    }
    [data-testid="stSidebar"] {
        background: #111827;
    }
    [data-testid="stSidebar"] * {
        color: #e5e7eb;
    }
    [data-testid="stSidebar"] [data-baseweb="select"] * {
        color: #111827;
    }
    .block-container {
        max-width: 1440px;
        padding-top: 2.2rem;
        padding-bottom: 3rem;
    }
    .hero {
        padding: 1.7rem 2rem;
        border-radius: 18px;
        color: white;
        background: linear-gradient(115deg, #172554 0%, #1d4ed8 58%, #0e7490 100%);
        margin-bottom: 1.4rem;
    }
    .hero h1 {
        color: white;
        margin: 0;
        font-size: 2.25rem;
    }
    .hero p {
        color: #dbeafe;
        margin: .5rem 0 0;
        font-size: 1rem;
    }
    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #e5eaf2;
        padding: 1rem 1.1rem;
        border-radius: 14px;
        box-shadow: 0 3px 14px rgba(15, 23, 42, .04);
    }
    div[data-testid="stMetricLabel"] {
        color: #64748b;
        font-size: .82rem;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.35rem;
    }
    h2, h3 {
        color: #172554;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if not DATA_PATH.is_file():
    st.error(f"Customer data file was not found: {DATA_PATH}")
    st.stop()
if not MODEL_PATH.is_file():
    st.error(f"Trained model file was not found: {MODEL_PATH}")
    st.stop()

customers = load_customers(str(DATA_PATH))
model = load_model(str(MODEL_PATH))
missing_columns = [column for column in REQUIRED_COLUMNS if column not in customers.columns]
if missing_columns:
    st.error(f"The customer data is missing required columns: {', '.join(missing_columns)}")
    st.stop()

customers = customers.copy()
customers["Cluster"] = model.predict(customers[FEATURES])
customers["Segment"] = customers["Cluster"].map(segment_name)

st.sidebar.markdown("## 🛍️ Customer insights")
st.sidebar.caption("Mall customer segmentation")
page = st.sidebar.radio(
    "Navigate",
    ["Overview", "Customer explorer", "Segment prediction"],
    label_visibility="collapsed",
)
st.sidebar.divider()
st.sidebar.caption("Segments are assigned by the saved K-Means model using annual income and spending score.")

if page == "Overview":
    st.markdown(
        """
        <div class="hero">
            <h1>Customer Segmentation</h1>
            <p>Understand who your customers are, how they spend, and where to focus next.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    segment_counts = customers["Segment"].value_counts()
    average_income = customers[FEATURES[0]].mean()
    average_spending = customers[FEATURES[1]].mean()
    largest_segment = segment_counts.idxmax()

    metric_columns = st.columns(4)
    metric_columns[0].metric("Customers", f"{len(customers):,}")
    metric_columns[1].metric("Segments", customers["Cluster"].nunique())
    metric_columns[2].metric("Avg. income", f"${average_income:.1f}k")
    metric_columns[3].metric("Avg. spend", f"{average_spending:.1f}/100")

    st.write("")
    chart_column, summary_column = st.columns([1.7, 1])
    with chart_column:
        st.subheader("Income and spending map")
        st.caption("Each point is a customer; color indicates the assigned segment.")
        st.scatter_chart(
            customers,
            x=FEATURES[0],
            y=FEATURES[1],
            color="Segment",
            height=390,
        )
    with summary_column:
        st.subheader("Segment sizes")
        counts = (
            customers["Segment"]
            .value_counts()
            .rename_axis("Segment")
            .rename("Customers")
        )
        st.bar_chart(counts, horizontal=True, height=390)

    st.subheader("At a glance")
    insight_columns = st.columns(2)
    insight_columns[0].info(
        f"**Largest group:** {largest_segment} with "
        f"{segment_counts[largest_segment]} customers "
        f"({segment_counts[largest_segment] / len(customers):.0%} of the dataset)."
    )
    average_spending_by_segment = customers.groupby("Segment")[
        "Spending Score (1-100)"
    ].mean()
    highest_spending = average_spending_by_segment.idxmax()
    insight_columns[1].success(
        f"**Highest average spending:** {highest_spending} "
        f"({average_spending_by_segment[highest_spending]:.1f}/100)."
    )

    with st.expander("What do the segments mean?"):
        for cluster, (name, description) in SEGMENT_INFO.items():
            if cluster in customers["Cluster"].unique():
                st.markdown(f"**{name}** — {description}")

elif page == "Customer explorer":
    st.markdown(
        """
        <div class="hero">
            <h1>Customer explorer</h1>
            <p>Filter the customer list to find the group you want to understand.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    filter_columns = st.columns([1, 1, 1.5])
    min_age = int(customers["Age"].min())
    max_age = int(customers["Age"].max())
    with filter_columns[0]:
        age_range = st.slider("Age range", min_age, max_age, (min_age, max_age))
    with filter_columns[1]:
        genders = sorted(customers["Genre"].dropna().unique().tolist())
        selected_genders = st.multiselect("Gender", genders, default=genders)
    with filter_columns[2]:
        segments = sorted(customers["Segment"].unique().tolist())
        selected_segments = st.multiselect("Customer segments", segments, default=segments)

    filtered = customers.loc[
        customers["Age"].between(age_range[0], age_range[1])
        & customers["Genre"].isin(selected_genders)
        & customers["Segment"].isin(selected_segments)
    ]
    st.caption(f"Showing **{len(filtered):,}** of **{len(customers):,}** customers")
    st.download_button(
        "Download filtered customers",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="filtered_customers.csv",
        mime="text/csv",
    )
    st.dataframe(
        filtered[["CustomerID", "Genre", "Age", *FEATURES, "Cluster", "Segment"]],
        hide_index=True,
        width="stretch",
    )

elif page == "Segment prediction":
    st.markdown(
        """
        <div class="hero">
            <h1>Segment prediction</h1>
            <p>Estimate the customer segment from annual income and spending score.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(
        "The trained model uses annual income and spending score only; age and gender do not affect this prediction."
    )

    input_columns = st.columns(2)
    with input_columns[0]:
        annual_income = st.slider(
            "Annual income (k$)",
            int(customers[FEATURES[0]].min()),
            int(customers[FEATURES[0]].max()),
            int(customers[FEATURES[0]].median()),
        )
    with input_columns[1]:
        spending_score = st.slider("Spending score", 1, 100, 50)

    prediction_input = pd.DataFrame(
        [[annual_income, spending_score]],
        columns=FEATURES,
    )
    predicted_cluster = int(model.predict(prediction_input)[0])
    predicted_name, description = SEGMENT_INFO.get(
        predicted_cluster,
        (f"Cluster {predicted_cluster}", "Assigned by the trained K-Means model."),
    )
    result_column, details_column = st.columns([1, 2])
    with result_column:
        st.metric("Predicted segment", predicted_name)
    with details_column:
        st.success(description)

    centers = pd.DataFrame(model.cluster_centers_, columns=FEATURES)
    center = centers.iloc[predicted_cluster]
    st.caption(
        f"Closest segment profile: income ${center[FEATURES[0]]:.1f}k · "
        f"spending score {center[FEATURES[1]]:.1f}"
    )
