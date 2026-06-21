# 📊 Decision Science Toolkit

A production-grade suite of predictive and inferential machine learning models designed to drive measurable business decisions. Built by a veteran Data Scientist/Quant to bridge the gap between statistical rigor and operational ROI.

> **"A model is completely worthless if it doesn't change a business decision for the better."**

## 🚀 Overview

This repository contains three end-to-end decision engines, complete with synthetic data generators, production-ready Python modules, automated CI/CD pipelines, and interactive Streamlit business dashboards.

### 1. 🎯 Uplift & Propensity Modeling (Marketing ROI)
* **The Problem:** Wasting marketing budget on customers who would have bought anyway ("Sure Things") or annoying those who will churn if contacted ("Sleeping Dogs").
* **The Solution:** A T-Learner Causal ML engine (XGBoost) that isolates the *Incremental Treatment Effect*.
* **The Impact:** Targets only the "Persuadables," maximizing marketing ROI.
* **Dashboard:** Interactive Budget Optimizer.

### 2. ⏳ Survival & Duration Analysis (Customer Retention)
* **The Problem:** Binary churn models tell you *if* a customer will leave, but not *when*, making intervention timing impossible.
* **The Solution:** Cox Proportional Hazards (Inferential) and Random Survival Forests (Predictive) to model the exact hazard rate and survival curves over time.
* **The Impact:** Triggers perfectly timed retention interventions right before the hazard rate spikes.
* **Dashboard:** Customer Lifespan Simulator.

### 3. 📦 Probabilistic Forecasting (Supply Chain Optimization)
* **The Problem:** Point forecasts are lies. Stocking the exact forecast guarantees a 50% stockout rate.
* **The Solution:** LightGBM Quantile Regression to generate 90% prediction intervals, combined with Prophet for time-series decomposition.
* **The Impact:** Translates statistical uncertainty into the Newsvendor Model, optimizing the financial trade-off between holding costs and stockout penalties.
* **Dashboard:** Inventory Cost Optimizer.

## 🛠️ Tech Stack

* **Core:** Python 3.10+, Pandas, NumPy, Scikit-Learn
* **Causal ML:** EconML, XGBoost
* **Survival Analysis:** Lifelines, Scikit-Survival
* **Forecasting:** Prophet, LightGBM
* **Dashboards:** Streamlit, Plotly
* **Engineering:** Pytest, Ruff, GitHub Actions (CI/CD)

## 🏃‍♂️ Quick Start

1. **Clone the repo:**
   ```bash
   git clone https://github.com/<your-username>/decision-science-toolkit.git
   cd decision-science-toolkit