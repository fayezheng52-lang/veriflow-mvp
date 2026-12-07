# 🛡️ VeriFlow: Bridging Deepfake KYC and AI Transaction Monitoring

**Capstone Project by Faye Zheng**

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://veriflow-mvp-hogynrwjms8j22p4iggnjh.streamlit.app/)

**Live Interactive Dashboard:** [https://veriflow-mvp-hogynrwjms8j22p4iggnjh.streamlit.app/](https://veriflow-mvp-hogynrwjms8j22p4iggnjh.streamlit.app/)

---

## Overview

Financial institutions typically operate **Know Your Customer (KYC)** onboarding and **downstream transaction monitoring** as disconnected silos. Generative AI deepfakes and synthetic identities bypass legacy biometric liveness checks, while static rule-based monitoring systems miss layered money movement and bury investigators in false-positive alerts.

**VeriFlow** bridges this gap by converting onboarding deepfake forensic scores (`0–100%`) into a real-time **Dynamic Risk Multiplier** (`0.75x–1.75x`) that adjusts downstream machine learning transaction scores—escalating high-risk synthetic accounts while suppressing routine alert noise for verified customers.

---

## How It Works

| Onboarding Deepfake Score | Risk Tier | Dynamic Multiplier | Downstream Monitoring Effect |
| :--- | :--- | :---: | :--- |
| **< 30%** | Verified Real | `0.75x` | Safely suppresses routine false-positive noise |
| **30% – 64%** | Borderline | `1.25x` | Applies elevated scrutiny without auto-rejection |
| **65% – 84%** | High AI Risk | `1.50x` | Elevates suspicious transfers in investigator queue |
| **85% – 100%** | Critical Synthetic | `1.75x` | Prioritizes synthetic identities for SAR review |

**Combined Risk Score:** `min(100, Base ML Fraud Score × Onboarding Risk Multiplier)`

---

## Experimental Results (Unseen Test Set)

Evaluated on a stratified 60/20/20 split of 10,000 PaySim-schema transactions (2,000 unseen test transactions, 70 fraud cases, `random_state=42`) paired with 10 KYC identity profiles (5 verified real portraits scoring `3%–12%` AI probability; 5 synthetic AI portraits scoring `97%`) using strictly pre-transaction behavioral features.

| Model | Precision | Recall | PR-AUC | Total Alerts | True Positives | False Positives | Workload Reduction |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Rule-Based Baseline** (`TRANSFER`/`CASH_OUT` > $10K) | 15.9% | 54.3% | 0.1823 | 239 | 38 | 201 | Baseline |
| **ML-Only Overlay** (Random Forest) | 48.2% | 92.9% | 0.6863 | 135 | 65 | 70 | -43.5% |
| **VeriFlow (ML + KYC Multiplier)** | **83.9%** | **67.1%** | **0.7872** | **56** | **47** | **9** | **-76.6%** |

* **+0.1009 PR-AUC lift** over behavioral ML alone (`0.7872` vs. `0.6863`)
* **95.5% reduction in false positives** compared to static rules (`201` → `9`)
* **+23.7% more true fraud caught** than the legacy rule baseline (`47` vs. `38`)

### Model Evaluation & Workload Charts

![Precision-Recall Performance](pr_auc_comparison.png)

![Investigator Alert Workload Reduction](workload_reduction.png)

---

## Dashboard Modules

1. **Project Overview:** Executive summary of the silo problem, dynamic multiplier architecture, evaluation metrics, and phased enterprise roadmap.
2. **Transaction Alert Queue:** Interactive alert triage table with a live **Alert Escalation Threshold** slider and **KYC Deepfake Risk Multiplier** toggle.
3. **KYC Investigator Dashboard:** Displays each customer's onboarding selfie (`CUST-101`–`CUST-110`), AI probability score, explainable forensic indicators, transaction history, and one-click SAR escalation (`FIN-2026-SCAMCENTERS`).
4. **Governance & Audit Log:** Timestamped, downloadable CSV audit trail recording human-in-the-loop investigator dispositions and reason codes.

---

## Repository Structure

```text
veriflow-mvp/
├── app.py                     # Interactive Streamlit dashboard
├── master_fincrime_data.csv   # Test-set transactions merged with KYC forensic profiles
├── metrics_summary.json       # Reproducible evaluation metrics (random_state=42)
├── images/                    # Onboarding portrait captures (CUST-101 to CUST-110)
├── pr_auc_comparison.png      # Precision-Recall comparison chart
├── workload_reduction.png     # Alert workload reduction bar chart
└── requirements.txt           # Python dependencies
