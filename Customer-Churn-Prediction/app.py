"""Streamlit customer churn dashboard."""
import json
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st
from src.data_preprocessing import load_data
from src.prediction import load_model, predict_customer

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Telco Churn Intelligence", page_icon="📉", layout="wide")
st.title("Telco Churn Intelligence")
st.caption("A transparent, locally trained customer churn prediction demo")
try:
    data = load_data(download=True)
except Exception as exc:
    st.error(f"Could not load the Telco dataset: {exc}")
    st.stop()
tabs = st.tabs(["Overview", "Customer prediction", "Model performance", "Business insights"])
with tabs[0]:
    churn = int(data["Churn"].sum()); total = len(data)
    a, b, c, d = st.columns(4)
    a.metric("Customers", f"{total:,}"); b.metric("Churn rate", f"{data.Churn.mean():.1%}")
    c.metric("Churned", f"{churn:,}"); d.metric("Retained", f"{total-churn:,}")
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(px.histogram(data, x="Churn", color="Churn", title="Customer churn distribution"), use_container_width=True)
    with col2:
        selection = st.selectbox("Explore churn by", ["Contract", "PaymentMethod", "InternetService"])
        rates = data.groupby(selection, observed=False).Churn.mean().reset_index(name="Churn rate")
        st.plotly_chart(px.bar(rates, x=selection, y="Churn rate", title=f"Churn rate by {selection}"), use_container_width=True)
with tabs[1]:
    st.write("Enter all customer attributes. The trained pipeline handles encoding and scaling.")
    customer = {}
    feature_data = data.drop(columns=["Churn", "customerID"], errors="ignore")
    with st.form("customer_form"):
        cols = st.columns(3)
        for i, name in enumerate(feature_data.columns):
            series = feature_data[name]
            with cols[i % 3]:
                if pd.api.types.is_numeric_dtype(series):
                    lo, hi = float(series.min()), float(series.max())
                    customer[name] = st.number_input(name, min_value=lo, max_value=hi, value=float(series.median()))
                else:
                    choices = sorted(series.dropna().astype(str).unique())
                    customer[name] = st.selectbox(name, choices)
        submitted = st.form_submit_button("Estimate churn risk", type="primary")
    if submitted:
        try:
            result = predict_customer(customer)
            st.metric("Predicted outcome", result["prediction"])
            st.progress(result["probability"], text=f"Churn probability: {result['probability']:.1%} · {result['risk']} risk")
            st.caption("Risk bands are illustrative thresholds. They are not calibrated retention policy cutoffs.")
        except FileNotFoundError as exc:
            st.warning(str(exc))
        except ValueError as exc:
            st.error(str(exc))
with tabs[2]:
    report_path = ROOT / "models" / "metrics.json"
    if not report_path.exists():
        st.info("Train models with `python train.py --download-data` to populate actual evaluation metrics.")
    else:
        report = json.loads(report_path.read_text(encoding="utf-8")); metrics = report["test_metrics"]
        st.subheader(f"Selected model: {report['selected_model']}")
        st.caption("Model choice uses cross-validation ROC-AUC on training data. Test data is held out until final evaluation.")
        st.dataframe(pd.DataFrame([metrics]).drop(columns="confusion_matrix"), use_container_width=True)
        st.write("Confusion matrix (actual rows, predicted columns)")
        st.dataframe(pd.DataFrame(metrics["confusion_matrix"], index=["Retained", "Churned"], columns=["Predicted retained", "Predicted churned"]))
        left, right = st.columns(2)
        with left:
            st.plotly_chart(px.line(x=report["roc_curve"]["fpr"], y=report["roc_curve"]["tpr"], labels={"x":"False positive rate", "y":"True positive rate"}, title="ROC curve"), use_container_width=True)
        with right:
            st.plotly_chart(px.line(x=report["pr_curve"]["recall"], y=report["pr_curve"]["precision"], labels={"x":"Recall", "y":"Precision"}, title="Precision-recall curve"), use_container_width=True)
        comparison = []
        for row in report["cv_results"]:
            comparison.append({"model": row["model"], **row["cv_scores"], "best_params": row["best_params"]})
        st.dataframe(pd.DataFrame(comparison), use_container_width=True)
        st.subheader("Permutation importance")
        st.caption("Change in held-out ROC-AUC after shuffling each feature; this is an association, not a causal effect.")
        importance = pd.DataFrame(report.get("permutation_importance", []))
        if not importance.empty:
            st.plotly_chart(px.bar(importance.head(10).sort_values("importance_mean"), x="importance_mean",
                                   y="feature", orientation="h", title="Top feature associations"),
                            use_container_width=True)
with tabs[3]:
    st.markdown("""
    **Interpret with care.** Contract, tenure, monthly charges, payment method and service mix are useful churn segments to inspect, but observed patterns are associations and do not establish causes.

    - Compare retention outreach by contract cohort and tenure; validate uplift before scaling.
    - Review payment friction and service experience for high-risk groups.
    - Use probability rankings with a retention team capacity and contact-cost policy.
    - Accuracy alone can hide missed churners when retained customers are the majority. Review recall, precision, ROC-AUC and the confusion matrix together.

    See `reports/figures/` for EDA plots generated from the source dataset.
    """)
