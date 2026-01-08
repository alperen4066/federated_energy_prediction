import os, json
import streamlit as st
import pandas as pd

st.set_page_config(page_title="FL Energy Demo", layout="wide")
st.title("Federated Learning Energy Prediction Demo")

out_dir = st.sidebar.text_input("Outputs folder", "outputs")

c_path = os.path.join(out_dir, "centralized_metrics.json")
r_path = os.path.join(out_dir, "fl_round_metrics.json")

if os.path.exists(c_path):
    c = json.load(open(c_path))
    st.subheader("Centralized baseline (test)")
    st.write(c)
else:
    st.warning("centralized_metrics.json not found yet")

if os.path.exists(r_path):
    rounds = json.load(open(r_path))
    df = pd.DataFrame(rounds)
    st.subheader("Federated training (val MAE over rounds)")
    st.line_chart(df.set_index("round")["val_mae"])
    st.dataframe(df)
else:
    st.warning("fl_round_metrics.json not found yet")
