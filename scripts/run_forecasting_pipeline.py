"""
Main execution script for the Forecasting pipeline.
"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from src.forecasting.models import ForecastingEngine

def main():
    print("="*50)
    print("STARTING FORECASTING PIPELINE")
    print("="*50)
    
    # 1. Load Data
    data_path = project_root / "data" / "processed" / "synthetic_retail_forecasting.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"Data not found at {data_path}. Run data/generate_forecasting_data.py first.")
        
    df = pd.read_csv(data_path, parse_dates=['date'])
    print(f"Loaded dataset with {len(df)} rows.")
    
    # 2. Feature Engineering
    engine = ForecastingEngine()
    df_feat = engine.create_features(df)
    
    # Define feature columns (everything except date and target)
    engine.feature_cols = [c for c in df_feat.columns if c not in ['date', 'demand']]
    
    # 3. Time-based Train/Test Split (Last 30 days for test)
    split_date = df_feat['date'].max() - pd.Timedelta(days=30)
    train_df = df_feat[df_feat['date'] <= split_date]
    test_df = df_feat[df_feat['date'] > split_date]
    
    print(f"Train size: {len(train_df)}, Test size: {len(test_df)}")
    
    # 4. Fit Inferential Model (Prophet)
    prophet_components = engine.fit_prophet(train_df)
    
    # 5. Fit Predictive Model (LightGBM)
    engine.fit_lightgbm(train_df)
    
    # 6. Predict on Test Set
    test_preds = engine.predict_lightgbm(test_df)
    test_preds['actual'] = test_df['demand'].values
    test_preds['date'] = test_df['date'].values
    
    # 7. Evaluate Point Forecast
    print("\n--- Evaluating LightGBM Point Forecast ---")
    rmse = np.sqrt(mean_squared_error(test_preds['actual'], test_preds['point_forecast']))
    mae = mean_absolute_error(test_preds['actual'], test_preds['point_forecast'])
    print(f"RMSE: {rmse:.2f}")
    print(f"MAE: {mae:.2f}")
    
    # 8. Evaluate Prediction Intervals (Coverage)
    coverage = ((test_preds['actual'] >= test_preds['lower_bound']) & 
                (test_preds['actual'] <= test_preds['upper_bound'])).mean()
    print(f"\n90% Prediction Interval Coverage: {coverage*100:.1f}% (Target: ~90%)")
    
    # 9. Feature Importance
    importance = pd.DataFrame({
        'feature': engine.feature_cols,
        'importance': engine.lgb_models['point'].feature_importance(importance_type='gain')
    }).sort_values(by='importance', ascending=False)
    
    # 10. Save Results
    output_dir = project_root / "results"
    output_dir.mkdir(exist_ok=True)
    
    test_preds.to_csv(output_dir / "forecast_test_results.csv", index=False)
    prophet_components.to_csv(output_dir / "prophet_components.csv", index=False)
    importance.to_csv(output_dir / "forecast_feature_importance.csv", index=False)
    
    # Save training actuals so the dashboard can show the full history leading up to the forecast
    train_actuals = train_df[['date', 'demand']].copy()
    train_actuals.to_csv(output_dir / "forecast_train_actuals.csv", index=False)
    
    print(f"\nPipeline complete. Results saved to {output_dir}")

if __name__ == "__main__":
    main()