"""
Main execution script for the Uplift Modeling pipeline.
"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from src.propensity_uplift.models import PropensityUpliftEngine
from src.propensity_uplift.evaluation import compute_qini_curve, evaluate_uplift_model

def main():
    print("="*50)
    print("STARTING UPLIFT MODELING PIPELINE")
    print("="*50)
    
    # 1. Load Data
    data_path = project_root / "data" / "processed" / "synthetic_marketing_uplift.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"Data not found at {data_path}. Run data/generate_synthetic_data.py first.")
        
    df = pd.read_csv(data_path)
    print(f"Loaded dataset with {len(df)} rows.")
    
    # 2. Prepare Features
    # Drop ground truth columns and target
    drop_cols = ['conversion', 'true_p_base', 'true_tau', 'y0', 'y1']
    feature_cols = [c for c in df.columns if c not in drop_cols + ['treatment']]
    
    # One-hot encode categorical variables
    df = pd.get_dummies(df, columns=['device_type'], drop_first=True)
    feature_cols = [c for c in df.columns if c not in drop_cols + ['treatment']]
    
    X = df[feature_cols]
    y = df['conversion']
    treatment = df['treatment']
    
    # 3. Train/Test Split (Stratified by treatment to maintain 50/50 split in both)
    X_train, X_test, y_train, y_test, t_train, t_test = train_test_split(
        X, y, treatment, test_size=0.3, random_state=42, stratify=treatment
    )
    
    # 4. Train Model
    engine = PropensityUpliftEngine()
    engine.fit(X_train, y_train, t_train)
    
    # 5. Predict
    uplift_scores_test = engine.predict_uplift(X_test)
    propensity_scores_test = engine.predict_propensity(X_test)
    
    # 6. Evaluate
    print("\n--- Evaluating Model ---")
    fractions, qini_scores, auuc = compute_qini_curve(
        y_test.values, t_test.values, uplift_scores_test
    )
    print(f"Area Under Uplift Curve (AUUC): {auuc:.4f}")
    
    decile_report = evaluate_uplift_model(
        y_test.values, t_test.values, uplift_scores_test
    )
    print("\nUplift by Decile (10 = Highest Predicted Uplift):")
    print(decile_report[['decile', 'count', 'treat_conv', 'ctrl_conv', 'uplift']].to_string(index=False))
    
    # 7. Feature Importance
    print("\n--- Top 5 Feature Importances ---")
    imp_df = engine.get_feature_importance()
    print(imp_df.head(5).to_string(index=False))
    
    # 8. Save Results
    output_dir = project_root / "results"
    output_dir.mkdir(exist_ok=True)
    
    decile_report.to_csv(output_dir / "uplift_decile_report.csv", index=False)
    imp_df.to_csv(output_dir / "feature_importance.csv", index=False)
    
    # Save test predictions for the dashboard
    test_results = X_test.copy()
    test_results['treatment'] = t_test.values
    test_results['conversion'] = y_test.values
    test_results['predicted_uplift'] = uplift_scores_test
    test_results['predicted_propensity'] = propensity_scores_test
    test_results.to_csv(output_dir / "test_predictions.csv", index=False)
    
    print(f"\nPipeline complete. Results saved to {output_dir}")

if __name__ == "__main__":
    main()