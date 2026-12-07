import os
from datetime import datetime
import pandas as pd
import streamlit as st
from PIL import Image

# ==========================================
# PAGE CONFIG & STYLING
# ==========================================
st.set_page_config(
    page_title="VeriFlow | FinCrime MVP",
    page_icon="🛡️",
    layout="wide",
)

# ==========================================
# LOAD DATA
# ==========================================
@st.cache_data
def load_data():
    if not os.path.exists("master_fincrime_data.csv"):
        return None
    return pd.read_csv("master_fincrime_data.csv")

df = load_data()

if df is None:
    st.error(
        "Could not find `master_fincrime_data.csv`. "
        "Please run `veriflow_pipeline.py` in Google Colab and upload the generated CSV to your GitHub repo."
    )
    st.stop()

if "audit_log" not in st.session_state:
    st.session_state.audit_log = []

if "cleared_customers" not in st.session_state:
    st.session_state.cleared_customers = set()

# ==========================================
# SIDEBAR NAVIGATION & CONTROLS
# ==========================================
st.sidebar.title("🛡️ VeriFlow Navigation")
st.sidebar.markdown("Use the radio buttons below to switch between modules.")

view = st.sidebar.radio(
    "Select View:",
    [
        "Transaction Alert Queue",
        "KYC Investigator Dashboard",
        "Governance & Audit Log",
    ],
)

st.sidebar.divider()
st.sidebar.subheader("Dynamic Risk Controls")
risk_threshold = st.sidebar.slider(
    "Alert Escalation Threshold (Combined Score)",
    min_value=30,
    max_value=95,
    value=75,
    step=5,
    help="Transactions with a Combined Risk Score at or above this threshold trigger an investigator alert.",
)

use_kyc_multiplier = st.sidebar.toggle(
    "Enable KYC Deepfake Risk Multiplier",
    value=True,
    help="Toggle OFF to see unadjusted ML scores; Toggle ON to apply the dynamic KYC onboarding multiplier.",
)

df_view = df.copy()
if use_kyc_multiplier:
    df_view["Active_Risk_Score"] = df_view["Combined_Risk_Score"]
else:
    df_view["Active_Risk_Score"] = df_view["ML_Fraud_Prob"]
    df_view["Onboarding_Risk_Multiplier"] = 1.00

df_view["Active_Alert"] = (df_view["Active_Risk_Score"] >= risk_threshold).astype(int)
df_view.loc[df_view["Customer_ID"].isin(st.session_state.cleared_customers), "Active_Alert"] = 0

# ==========================================
# VIEW 1: TRANSACTION ALERT QUEUE
# ==========================================
if view == "Transaction Alert Queue":
    st.title("Transaction Alert Queue")
    st.caption("AI-driven transaction monitoring prioritizing highest-risk events using KYC onboarding integrity.")

    total_alerts = int(df_view["Active_Alert"].sum())
    high_risk_alerts = int((df_view["Active_Risk_Score"] >= 85).sum())
    legacy_alerts = int(df_view["Legacy_Rule_Triggered"].sum())
    fp_suppressed = int(
        ((df_view["Legacy_Rule_Triggered"] == 1) & (df_view["Active_Alert"] == 0) & (df_view["isFraud"] == 0)).sum()
    )
    workload_delta = legacy_alerts - total_alerts

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Active Alerts", f"{total_alerts:,}", delta=f"{-workload_delta:+,} vs Legacy Rules", delta_color="inverse")
    col2.metric("High-Risk Alerts (≥85)", f"{high_risk_alerts:,}")
    col3.metric("Legacy Rule Alerts", f"{legacy_alerts:,}")
    col4.metric("False Positives Suppressed", f"{fp_suppressed:,}", delta="Verified KYC Noise Reduced")

    st.divider()
    st.subheader("Prioritized Alert Queue")

    filter_col1, filter_col2 = st.columns([2, 1])
    with filter_col1:
        show_only_alerts = st.checkbox("Show only flagged alerts (≥ threshold)", value=True)
    with filter_col2:
        selected_kyc_filter = st.selectbox("Filter by KYC Profile:", ["All", "AI", "Real"])

    queue_df = df_view[~df_view["Customer_ID"].isin(st.session_state.cleared_customers)].copy()
    if show_only_alerts:
        queue_df = queue_df[queue_df["Active_Alert"] == 1]
    if selected_kyc_filter != "All":
        queue_df = queue_df[queue_df["KYC_Label"] == selected_kyc_filter]

    display_cols = [
        "Transaction_ID",
        "Customer_ID",
        "type",
        "Transaction_Amount",
        "Legacy_Rule_Triggered",
        "Deepfake_Score",
        "Onboarding_Risk_Multiplier",
        "ML_Fraud_Prob",
        "Active_Risk_Score",
    ]

    queue_df = queue_df.sort_values(by="Active_Risk_Score", ascending=False)

    st.dataframe(
        queue_df[display_cols].head(100),
        use_container_width=True,
        hide_index=True,
        column_config={
            "Transaction_Amount": st.column_config.NumberColumn("Amount ($)", format="$%.2f"),
            "Legacy_Rule_Triggered": st.column_config.CheckboxColumn("Legacy Rule"),
            "Deepfake_Score": st.column_config.ProgressColumn("Deepfake Score", min_value=0, max_value=100, format="%.0f%%"),
            "Onboarding_Risk_Multiplier": st.column_config.NumberColumn("KYC Multiplier", format="%.2fx"),
            "ML_Fraud_Prob": st.column_config.NumberColumn("Base ML Score", format="%.1f"),
            "Active_Risk_Score": st.column_config.ProgressColumn("Combined Risk Score", min_value=0, max_value=100, format="%.1f"),
        },
    )

# ==========================================
# VIEW 2: KYC INVESTIGATOR DASHBOARD
# ==========================================
elif view == "KYC Investigator Dashboard":
    st.title("KYC Investigator Dashboard")
    st.caption("Deepfake detection module and explainable AI (XAI) forensic review for identity verification.")

    customer_ids = sorted(df_view["Customer_ID"].unique().tolist())
    default_idx = customer_ids.index("CUST-108") if "CUST-108" in customer_ids else 0
    selected_cust = st.selectbox("Select Customer ID to Investigate:", customer_ids, index=default_idx)

    cust_df = df_view[df_view["Customer_ID"] == selected_cust]
    cust_info = cust_df.iloc[0]

    df_score = float(cust_info["Deepfake_Score"])
    multiplier = float(cust_info["Onboarding_Risk_Multiplier"])
    kyc_label = str(cust_info["KYC_Label"])
    confidence = str(cust_info.get("Confidence_Level", "High confidence"))
    detailed_reasoning = str(cust_info.get("Detailed_Reasoning", cust_info.get("Anomaly_Note", "")))
    key_indicators_raw = str(cust_info.get("Key_Indicators", ""))
    visual_patterns_raw = str(cust_info.get("Visual_Patterns", ""))

    st.divider()
    st.subheader(f"Identity Verification Review: {selected_cust}")

    img_col, analysis_col = st.columns([1, 1.5], gap="large")

    with img_col:
        st.markdown("**User Selfie (Liveness Check Capture)**")
        img_path = None
        for ext in [".jpg", ".jpeg", ".png"]:
            candidate = os.path.join("images", f"{selected_cust}{ext}")
            if os.path.exists(candidate):
                img_path = candidate
                break

        if img_path:
            st.image(Image.open(img_path), caption=f"Onboarding Capture — {selected_cust}", use_container_width=True)
        else:
            st.info(
                f"No image found at `images/{selected_cust}.jpg` (or `.jpeg` / `.png`). "
                "Upload your face images to the `images/` folder in GitHub to display them here."
            )

        # Optional Detection Heatmap (displays automatically if uploaded as e.g. CUST-108_heatmap.png)
        heatmap_path = None
        for ext in [".png", ".jpg", ".jpeg"]:
            candidate = os.path.join("images", f"{selected_cust}_heatmap{ext}")
            if os.path.exists(candidate):
                heatmap_path = candidate
                break

        if heatmap_path:
            st.markdown("**AI Detection Heatmap**")
            st.image(Image.open(heatmap_path), caption=f"Synthetic Artifact Heatmap — {selected_cust}", use_container_width=True)

    with analysis_col:
        st.markdown("**Deepfake AI Analysis & Risk Multiplier**")
        if df_score >= 80:
            st.error(f"🔴 HIGH RISK (SYNTHETIC) — AI Probability: **{df_score:.0f}%** ({confidence})")
        elif df_score >= 50:
            st.warning(f"🟡 MEDIUM RISK — AI Probability: **{df_score:.0f}%** ({confidence})")
        else:
            st.success(f"🟢 LOW RISK (VERIFIED REAL) — AI Probability: **{df_score:.0f}%** ({confidence})")

        m1, m2 = st.columns(2)
        m1.metric("Onboarding Risk Multiplier", f"{multiplier:.2f}x")
        m2.metric("KYC Classification", "Synthetic / AI Flagged" if kyc_label == "AI" else "Verified Real Identity")

        st.markdown("**Detailed Forensic Reasoning**")
        st.info(detailed_reasoning)

        tab1, tab2 = st.tabs(["🔍 Key Indicators", "🎨 Visual Patterns"])
        with tab1:
            if key_indicators_raw:
                for item in [x.strip() for x in key_indicators_raw.split("|") if x.strip()]:
                    st.markdown(f"- {item}")
        with tab2:
            if visual_patterns_raw:
                for item in [x.strip() for x in visual_patterns_raw.split("|") if x.strip()]:
                    st.markdown(f"- {item}")

        st.divider()
        st.markdown("**Human-in-the-Loop Disposition**")
        action_col1, action_col2 = st.columns(2)
        with action_col1:
            if st.button("🚨 Escalate to SAR", use_container_width=True, type="primary"):
                st.session_state.audit_log.append({
                    "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Customer_ID": selected_cust,
                    "Deepfake_Score": f"{df_score:.0f}%",
                    "Decision": "Escalated to SAR",
                    "Reason_Code": "FIN-2026-SCAMCENTERS / Synthetic Identity",
                })
                st.toast(f"{selected_cust} escalated to SAR and logged for audit.")
        wwith action_col2:
            if st.button("✅ Clear & Suppress False Positive", use_container_width=True):
                st.session_state.audit_log.append({
                    "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Customer_ID": selected_cust,
                    "Deepfake_Score": f"{df_score:.0f}%",
                    "Decision": "Cleared (False Positive)",
                    "Reason_Code": "Verified Biometric Integrity",
                })
                st.session_state.cleared_customers.add(selected_cust)
                st.toast(f"{selected_cust} cleared and removed from the alert queue.")

    st.divider()
    st.subheader(f"Transaction History for {selected_cust}")
    st.dataframe(
        cust_df[[
            "Transaction_ID", "type", "Transaction_Amount",
            "Legacy_Rule_Triggered", "ML_Fraud_Prob", "Active_Risk_Score", "Active_Alert"
        ]].sort_values(by="Active_Risk_Score", ascending=False),
        use_container_width=True,
        hide_index=True,
        column_config={
            "Transaction_Amount": st.column_config.NumberColumn("Amount ($)", format="$%.2f"),
            "Legacy_Rule_Triggered": st.column_config.CheckboxColumn("Legacy Rule"),
            "Active_Alert": st.column_config.CheckboxColumn("VeriFlow Alert"),
        },
    )

# ==========================================
# VIEW 3: GOVERNANCE & AUDIT LOG
# ==========================================
elif view == "Governance & Audit Log":
    st.title("Model Governance & Investigator Audit Trail")
    st.caption("Regulatory auditability, explainability controls, and human-in-the-loop decisions.")

    if len(st.session_state.audit_log) == 0:
        st.info("No investigator decisions logged yet. Go to the **KYC Investigator Dashboard** to escalate or clear a customer.")
    else:
        log_df = pd.DataFrame(st.session_state.audit_log)
        st.dataframe(log_df, use_container_width=True, hide_index=True)

        csv_bytes = log_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Audit Trail CSV",
            data=csv_bytes,
            file_name="veriflow_audit_trail.csv",
            mime="text/csv",
        )
