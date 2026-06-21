"""
Main execution script for the Survival Analysis pipeline.
"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sksurv.metrics import concordance_index_censored

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from src.survival_analysis.models import SurvivalEngine

def main():
    print("="*50)
    print("STARTING SURVIVAL ANALYSIS PIPELINE")
    print("="*50)
    
    # 1. Load Data
    data_path = project_root / "data" / "processed" / "synthetic_survival_churn.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"Data not found at {data_path}. Run data/generate_survival_data.py first.")
        
    df = pd.read_csv(data_path)
    print(f"Loaded dataset with {len(df)} rows.")
    
    # 2. Train/Test Split (Stratified by event to maintain churn ratio)
    train_df, test_df = train_test_split(df, test_size=0.3, random_state=42, stratify=df['churned'])
    
    # 3. Initialize Engine
    engine = SurvivalEngine()
    
    # 4. Prepare Data
    train_model, X_train, y_train = engine.prepare_data(train_df)
    test_model, X_test, y_test = engine.prepare_data(test_df)
    
    # 5. Fit Inferential Model (Cox PH)
    cox_summary = engine.fit_cox(train_model)
    print("\n--- Cox Proportional Hazards: Hazard Ratios ---")
    print("Hazard Ratio > 1 means increased risk of churn.")
    print(cox_summary.sort_values(by='exp(coef)', ascending=False).head(10))
    
    # 6. Fit Predictive Model (Random Survival Forest)
    engine.fit_rsf(X_train, y_train)
    
    # 7. Evaluate Predictive Model
    print("\n--- Evaluating Random Survival Forest ---")
    risk_scores = engine.predict_risk_score(X_test)
    
    # Calculate C-Index
    c_index_result = concordance_index_censored(y_test['churned'], y_test['duration_days'], risk_scores)
    c_index = c_index_result[0]
    print(f"Concordance Index (C-Index): {c_index:.4f}")
    print("(0.5 = Random, 1.0 = Perfect Prediction)")
    
    # 8. Predict Survival Curves for a sample of test users
    survival_funcs = engine.predict_survival_function(X_test)
    
    # 9. Save Results
    output_dir = project_root / "results"
    output_dir.mkdir(exist_ok=True)
    
    cox_summary.to_csv(output_dir / "cox_hazard_ratios.csv")
    
    # Save risk scores and actuals for dashboard
    eval_df = test_model[['duration_days', 'churned']].copy()
    eval_df['predicted_risk_score'] = risk_scores
    eval_df.to_csv(output_dir / "survival_eval.csv", index=False)
    
    # Save a sample of survival curves (first 100 users)
    # The index of survival_funcs corresponds to the rows in X_test
    survival_funcs.iloc[:100].T.to_csv(output_dir / "sample_survival_curves.csv")
    
    print(f"\nPipeline complete. Results saved to {output_dir}")

if __name__ == "__main__":
    main()