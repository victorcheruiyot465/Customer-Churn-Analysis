from pathlib import Path
import json
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from src.data import save_data
from src.modeling import train_and_evaluate

st.set_page_config(page_title="Customer Churn Lab", page_icon="◒", layout="wide")
st.markdown("""
<style>
.stApp {background:#10151d;color:#f2eee2}
[data-testid="stSidebar"] {background:#171d27}
h1,h2,h3 {letter-spacing:-.03em}
div[data-testid="stMetric"] {background:#1b222d;padding:16px;border:1px solid #363c47;border-radius:12px}
.stButton>button {background:#d8b75a;color:#15191f;border:0;border-radius:7px;font-weight:700}
</style>
""", unsafe_allow_html=True)

st.title("Customer Churn Lab")
st.caption("Explore a reproducible synthetic churn dataset, compare models, and inspect the drivers they learn.")
st.warning("Synthetic portfolio demo only. Scores are not customer-level decisions or evidence of real business performance.", icon="⚠️")

with st.sidebar:
    st.header("Experiment")
    rows=st.slider("Synthetic customers",1000,10000,5000,500)
    seed=st.number_input("Random seed",min_value=0,max_value=99999,value=42)
    run=st.button("Run comparison",use_container_width=True)

if run or "churn_result" not in st.session_state:
    with st.spinner("Generating data and evaluating three models..."):
        frame=save_data(n=int(rows),seed=int(seed))
        result=train_and_evaluate(frame)
        st.session_state["churn_result"]={"rows":int(rows),"seed":int(seed),"metrics":result["metrics"]}
        st.session_state["churn_frame"]=frame

if "churn_result" in st.session_state:
    result=st.session_state["churn_result"]
    frame=st.session_state["churn_frame"]
    metrics=result["metrics"]
    selected=max(metrics,key=lambda name:metrics[name]["roc_auc"])
    report=metrics[selected]["classification_report"]
    st.caption(f"Experiment: {result['rows']:,} synthetic customers · seed {result['seed']}")
    a,b,c,d=st.columns(4)
    a.metric("Selected model",selected.replace("_"," ").title())
    b.metric("Holdout ROC-AUC",f"{metrics[selected]['roc_auc']:.3f}")
    c.metric("Churn precision",f"{report['1']['precision']:.1%}")
    d.metric("Churn recall",f"{report['1']['recall']:.1%}")
    left,right=st.columns([1.1,0.9])
    with left:
        st.subheader("Model comparison")
        compare=pd.DataFrame({name:{"ROC-AUC":item["roc_auc"],"Precision":item["classification_report"]["1"]["precision"],"Recall":item["classification_report"]["1"]["recall"]} for name,item in metrics.items()}).T
        st.bar_chart(compare)
    with right:
        st.subheader("Churn patterns")
        st.bar_chart(frame.groupby("contract_type")["churn"].mean().rename("Synthetic churn share"))
    st.subheader("Model detail")
    st.dataframe(pd.DataFrame(metrics).T[["roc_auc"]].sort_values("roc_auc",ascending=False),use_container_width=True)
    with st.expander("Data sample and definitions"):
        st.dataframe(frame.head(20),use_container_width=True)
        st.markdown("**Target:** synthetic binary churn label. Feature relationships are generated for teaching and are not causal findings.")
