
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# ---------------- PAGE SETUP ----------------

st.set_page_config(
    page_title="ChurnGuard",
    page_icon="CG",
    layout="wide"
)

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "model" / "churnguard_artifacts.joblib"
DATA_PATH = BASE / "telco_data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
SEGMENT_PATH = BASE / "customer_segments.json"

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg,#F2F7FC,#EAF7F3);
}
.block-container {
    max-width:1250px;
    padding-top:1.5rem;
}
.hero {
    background:white;
    padding:30px;
    border-radius:18px;
    margin-bottom:25px;
    border:1px solid #DCE9F1;
    box-shadow:0 3px 12px rgba(20,60,90,0.05);
}
.hero h1 {
    color:#123B5D;
    font-size:38px;
    font-weight:800;
}
.hero p {
    color:#527087;
    font-size:16px;
}
h2,h3,h4 {
    color:#123B5D;
}
div[data-testid="stForm"] {
    background:white;
    padding:20px;
    border-radius:15px;
    border:1px solid #DCE9F1;
}
.stButton>button {
    background:linear-gradient(100deg,#155E82,#087F70);
    color:white !important;
    font-weight:800;
    border:0;
    border-radius:12px;
    min-height:50px;
}
div[data-testid="stMetric"] {
    background:white;
    padding:15px;
    border-radius:12px;
    border:1px solid #DCE9F1;
}
</style>

<div class="hero">
<h1>ChurnGuard</h1>
<p>Customer Churn Prediction & Intelligence Dashboard</p>
<p>Understand customer churn risk and discover opportunities to improve retention.</p>
</div>
""", unsafe_allow_html=True)


# ---------------- LOAD FILES ----------------

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        return None
    df = pd.read_csv(DATA_PATH)
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"].astype(str).str.strip().replace("", np.nan),
        errors="coerce"
    ).fillna(0)
    return df

@st.cache_data
def load_segments():
    if SEGMENT_PATH.exists():
        try:
            with open(SEGMENT_PATH, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

artifacts = load_model()
model = artifacts["model"]
preprocessor = artifacts["preprocessor"]
kmeans = artifacts["kmeans"]
feature_columns = artifacts["feature_columns"]

dataset = load_data()
segment_data = load_segments()


# ---------------- SEGMENT HELPERS ----------------

def get_segment_info(cluster):
    keys = [str(cluster), f"Cluster {cluster}", f"cluster_{cluster}"]

    if isinstance(segment_data, dict):
        for key in keys:
            value = segment_data.get(key)
            if isinstance(value, dict):
                return value
        segments = segment_data.get("segments", [])
    elif isinstance(segment_data, list):
        segments = segment_data
    else:
        segments = []

    for item in segments:
        if str(item.get("cluster", item.get("cluster_id", ""))) == str(cluster):
            return item
    return {}


def clean_segment_name(info):
    name = info.get("name") or info.get("segment_name") or info.get("title")
    if not name or str(name).lower().startswith("cluster"):
        return "Customer Segment"
    return str(name)


def prepare_features(df):
    df = df.copy()

    if "tenure_group" not in df.columns:
        df["tenure_group"] = pd.cut(
            df["tenure"],
            bins=[-1, 12, 24, 48, 72],
            labels=["0-12", "13-24", "25-48", "49-72"]
        )

    for col, value in {
        "Partner": "No",
        "Dependents": "No",
        "MultipleLines": "No"
    }.items():
        if col in feature_columns and col not in df.columns:
            df[col] = value

    X = df[feature_columns].copy()

    for col in artifacts.get("numeric_features", []):
        if col in X.columns:
            X[col] = pd.to_numeric(X[col], errors="coerce").fillna(0)

    for col in artifacts.get("categorical_features", []):
        if col in X.columns:
            X[col] = X[col].fillna("No").astype(str)

    return X


@st.cache_data
def get_segment_statistics():
    if dataset is None:
        return {}

    try:
        X = prepare_features(dataset)
        transformed = preprocessor.transform(X)

        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()

        labels = kmeans.predict(transformed)
        stats = {}

        for cluster_id in np.unique(labels):
            mask = labels == cluster_id
            churn = (
                dataset.loc[mask, "Churn"].astype(str).str.lower() == "yes"
            ).mean() * 100

            stats[int(cluster_id)] = {
                "count": int(mask.sum()),
                "churn_rate": float(churn)
            }

        return stats
    except Exception:
        return {}


segment_stats = get_segment_statistics()


# ---------------- CUSTOMER FORM ----------------

st.markdown("## Customer Information")

with st.form("customer_form"):
    st.markdown("### Personal Information")
    c1, c2 = st.columns(2)

    with c1:
        gender = st.selectbox("Gender", ["Female", "Male"])
    with c2:
        senior = st.selectbox(
            "Senior Citizen", [0, 1],
            format_func=lambda x: "Yes" if x else "No"
        )

    st.markdown("### Service Information")
    c1, c2 = st.columns(2)

    with c1:
        phone = st.selectbox("Phone Service", ["Yes", "No"])
        internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
        backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])

    with c2:
        protection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
        support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
        tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
        movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])

    st.markdown("### Contract & Billing")
    c1, c2 = st.columns(2)

    with c1:
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment = st.selectbox("Payment Method", [
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"
        ])

    with c2:
        tenure = st.number_input("Tenure (Months)", 0, 72, 12)
        monthly = st.number_input("Monthly Charges ($)", 0.0, value=70.0)
        total = st.number_input("Total Charges ($)", 0.0, value=840.0)

    submitted = st.form_submit_button(
        "Predict Customer Churn",
        use_container_width=True
    )


# ---------------- PREDICTION ----------------

if submitted:
    if internet == "No":
        security = backup = protection = support = tv = movies = "No internet service"

    multiple = "No phone service" if phone == "No" else "No"

    tenure_group = (
        "0-12" if tenure <= 12 else
        "13-24" if tenure <= 24 else
        "25-48" if tenure <= 48 else "49-72"
    )

    customer = {
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": "No",
        "Dependents": "No",
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple,
        "InternetService": internet,
        "OnlineSecurity": security,
        "OnlineBackup": backup,
        "DeviceProtection": protection,
        "TechSupport": support,
        "StreamingTV": tv,
        "StreamingMovies": movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total,
        "tenure_group": tenure_group
    }

    try:
        X = pd.DataFrame([customer])[feature_columns]
        transformed = preprocessor.transform(X)

        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()

        prediction = int(model.predict(transformed)[0])
        probability = float(model.predict_proba(transformed)[0][1]) * 100
        cluster = int(kmeans.predict(transformed)[0])

        if probability >= 60:
            risk, color, bg = "High", "#DC3545", "#FFF0F1"
            actions = [
                ("Contact the customer", "Reach out to understand their concerns."),
                ("Offer a suitable plan", "Explore pricing and contract options."),
                ("Improve service experience", "Check for billing or support issues.")
            ]
        elif probability >= 30:
            risk, color, bg = "Medium", "#D18B18", "#FFF8E8"
            actions = [
                ("Monitor customer activity", "Watch for changes in usage and engagement."),
                ("Encourage longer contracts", "Explain the benefits of longer-term plans."),
                ("Offer helpful support", "Check whether the customer needs assistance.")
            ]
        else:
            risk, color, bg = "Low", "#087F70", "#EAF7F1"
            actions = [
                ("Maintain service quality", "Continue providing a reliable experience."),
                ("Build customer loyalty", "Share useful service benefits."),
                ("Continue engagement", "Keep the customer informed about services.")
            ]

        # ---------------- RESULT ----------------

        st.markdown("## Churn Prediction Result")

        result = (
            "CUSTOMER IS LIKELY TO CHURN"
            if prediction == 1 else "CUSTOMER IS LIKELY TO STAY"
        )
        result_color = "#C62845" if prediction == 1 else "#087F70"
        result_bg = "#FFF0F1" if prediction == 1 else "#EAF7F1"

        st.markdown(f"""
        <div style="background:{result_bg};padding:22px;border-radius:15px;
        border-left:6px solid {result_color};">
        <h2 style="color:{result_color};margin:0;">{result}</h2>
        <p style="color:#31536D;">Individual predicted churn probability: <b>{probability:.1f}%</b></p>
        </div>
        """, unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        c1.metric("Churn Probability", f"{probability:.1f}%")
        c2.metric("Risk Level", risk)

        # ---------------- PROBABILITY GAUGE ----------------

        st.markdown("## Churn Probability Overview")

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=probability,
            number={"suffix": "%"},
            title={"text": "Predicted Churn Probability"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#087F70"},
                "steps": [
                    {"range": [0, 30], "color": "#DDF3E9"},
                    {"range": [30, 60], "color": "#FFF0CB"},
                    {"range": [60, 100], "color": "#FADADD"}
                ]
            }
        ))
        fig.update_layout(height=270, paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

        # ---------------- CUSTOMER SEGMENT ----------------

        st.markdown("## Customer Segment Analysis")

        info = get_segment_info(cluster)
        name = clean_segment_name(info)
        description = info.get(
            "description",
            "Customers grouped by similar characteristics."
        )

        stats = segment_stats.get(cluster, {})
        count = stats.get(
            "count",
            info.get("customer_count", info.get("count", 0))
        )
        churn_rate = float(stats.get(
            "churn_rate", info.get("churn_rate", 0)
        ) or 0)

        if cluster not in segment_stats and 0 <= churn_rate <= 1:
            churn_rate *= 100

        if churn_rate >= 50:
            tendency, seg_color = "High", "#DC3545"
        elif churn_rate >= 25:
            tendency, seg_color = "Medium", "#D18B18"
        else:
            tendency, seg_color = "Low", "#087F70"

        st.markdown(f"""
        <div style="background:linear-gradient(110deg,#102F50,#087F70);
        padding:22px;border-radius:16px;">
        <h2 style="color:white;margin:0;">{name}</h2>
        <p style="color:#E3F5F5;">{description}</p>
        </div>
        """, unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        c1.metric("Customers in This Segment", f"{int(count):,}")
        c2.metric("Historical Segment Churn Rate", f"{churn_rate:.1f}%")

        st.markdown(f"""
        <div style="background:white;padding:17px;border-radius:13px;
        border-left:5px solid {seg_color};margin-top:12px;">
        <h4 style="color:{seg_color};margin:0;">
        Segment Churn Tendency: {tendency}</h4>
        <p style="color:#31536D;">
        This represents the historical churn pattern of this segment,
        not the individual customer's predicted churn probability.</p>
        </div>
        """, unsafe_allow_html=True)

        # ---------------- CUSTOMER INSIGHTS ----------------

        st.markdown("## Customer Insights")
        c1, c2 = st.columns(2)

        with c1:
            billing = go.Figure(go.Bar(
                x=["Monthly Charges", "Total Charges"],
                y=[monthly, total],
                marker_color=["#155E82", "#087F70"],
                text=[f"${monthly:,.2f}", f"${total:,.2f}"],
                textposition="outside"
            ))
            billing.update_layout(
                title="Customer Billing Overview",
                yaxis_title="Amount ($)",
                yaxis_tickprefix="$",
                height=340,
                paper_bgcolor="rgba(0,0,0,0)"
            )
            st.plotly_chart(billing, use_container_width=True)

        with c2:
            tenure_fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=tenure,
                number={"suffix": " months"},
                title={"text": "Customer Tenure"},
                gauge={
                    "axis": {"range": [0, 72]},
                    "bar": {"color": "#155E82"},
                    "steps": [
                        {"range": [0, 12], "color": "#FADADD"},
                        {"range": [12, 36], "color": "#FFF0CB"},
                        {"range": [36, 72], "color": "#DDF3E9"}
                    ]
                }
            ))
            tenure_fig.update_layout(
                height=340,
                paper_bgcolor="rgba(0,0,0,0)"
            )
            st.plotly_chart(tenure_fig, use_container_width=True)

        # ---------------- RECOMMENDATIONS ----------------

        st.markdown("## Retention Recommendations")

        st.markdown(f"""
        <div style="background:{bg};padding:17px;border-radius:13px;
        border-left:5px solid {color};">
        <h3 style="color:{color};margin:0;">{risk} Risk – Recommended Actions</h3>
        <p style="color:#31536D;">Suggested actions based on this customer's predicted risk.</p>
        </div>
        """, unsafe_allow_html=True)

        for title, description in actions:
            st.markdown(f"""
            <div style="background:white;padding:15px;border-radius:12px;
            border:1px solid #DCE9F1;margin-top:10px;">
            <h4 style="color:#087F70;margin:0;">{title}</h4>
            <p style="color:#31536D;margin-bottom:0;">{description}</p>
            </div>
            """, unsafe_allow_html=True)

    except Exception as e:
        st.error("Prediction could not be completed. Please check the model and input data.")
        st.exception(e)


# ---------------- OVERALL STATISTICS ----------------

if dataset is not None:
    st.markdown("---")
    st.markdown("## Overall Customer Statistics")

    churned = (dataset["Churn"].astype(str).str.lower() == "yes").sum()
    stayed = len(dataset) - churned
    rate = churned / len(dataset) * 100 if len(dataset) else 0

    c1, c2 = st.columns(2)
    c1.metric("Customers Churned", f"{churned:,}")
    c2.metric("Overall Churn Rate", f"{rate:.1f}%")

    c1, c2 = st.columns(2)

    with c1:
        pie = px.pie(
            names=["Stayed", "Churned"],
            values=[stayed, churned],
            title="Customer Churn Distribution",
            hole=0.45,
            color_discrete_sequence=["#087F70", "#DC5368"]
        )
        st.plotly_chart(pie, use_container_width=True)

    with c2:
        contract_data = dataset.groupby("Contract", observed=False)["Churn"].apply(
            lambda x: (x.astype(str).str.lower() == "yes").mean() * 100
        ).reset_index(name="Churn Rate")

        bar = px.bar(
            contract_data,
            x="Contract",
            y="Churn Rate",
            title="Churn Rate by Contract Type",
            text_auto=".1f",
            color="Churn Rate",
            color_continuous_scale=["#8ED8C0", "#155E82"]
        )
        bar.update_layout(coloraxis_showscale=False)
        st.plotly_chart(bar, use_container_width=True)


# ---------------- FOOTER ----------------

st.markdown("---")
st.markdown("""
<div style="text-align:center;color:#527087;padding:12px;">
<b style="color:#155E82;">ChurnGuard</b><br>
Customer Churn Prediction & Intelligence Dashboard
</div>
""", unsafe_allow_html=True)
