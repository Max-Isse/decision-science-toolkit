"""
Survival Analysis Modeling Engine.
Implements Inferential (Cox PH) and Predictive (Random Survival Forest) models.
"""
import pandas as pd
import numpy as np
from lifelines import CoxPHFitter
from sksurv.ensemble import RandomSurvivalForest
from sksurv.util import Surv
from typing import Tuple, Dict

class SurvivalEngine:
    def __init__(self):
        self.cph = CoxPHFitter(penalizer=0.1) # L2 regularization to prevent overfitting
        self.rsf = RandomSurvivalForest(n_estimators=100, min_samples_split=10, random_state=42)
        self.feature_cols = None
        
    def prepare_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
        """Prepares data for both Lifelines and Scikit-Survival."""
        # Drop ground truth
        drop_cols = ['true_raw_churn_time']
        df_clean = df.drop(columns=[c for c in drop_cols if c in df.columns])
        
        # One-hot encode categoricals for modeling
        df_model = pd.get_dummies(df_clean, columns=['tier'], drop_first=False)
        # Ensure boolean columns are int for scikit-survival
        df_model['is_annual_contract'] = df_model['is_annual_contract'].astype(int)
        
        self.feature_cols = [c for c in df_model.columns if c not in ['duration_days', 'churned']]
        
        # Format for scikit-survival (requires structured array for y)
        y_sksurv = Surv.from_dataframe('churned', 'duration_days', df_model)
        X_sksurv = df_model[self.feature_cols]
        
        return df_model, X_sksurv, y_sksurv

    def fit_cox(self, df_model: pd.DataFrame) -> pd.DataFrame:
        """Fits the Cox Proportional Hazards model for inferential insights."""
        print("Fitting Cox Proportional Hazards Model...")
        # Lifelines expects duration and event in the dataframe
        self.cph.fit(df_model, duration_col='duration_days', event_col='churned')
        return self.cph.summary[['coef', 'exp(coef)', 'p']]

    def fit_rsf(self, X: pd.DataFrame, y: np.ndarray) -> 'SurvivalEngine':
        """Fits the Random Survival Forest for predictive survival curves."""
        print("Fitting Random Survival Forest...")
        self.rsf.fit(X, y)
        return self

    def predict_survival_function(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Predicts the survival function S(t) for each individual.
        Returns a DataFrame where rows are customers, columns are time points.
        """
        # This returns an array of StepFunction objects
        surv_funcs = self.rsf.predict_survival_function(X)
        
        # Get the unique time points the model was trained on
        times = self.rsf.is_event_time_
        
        # Evaluate each customer's step function at these time points
        # This creates a 2D array of shape (n_samples, n_times)
        surv_probs = np.vstack([f(times) for f in surv_funcs])
        
        # Convert to a clean Pandas DataFrame
        return pd.DataFrame(surv_probs, columns=times)

    def predict_risk_score(self, X: pd.DataFrame) -> np.ndarray:
        """Predicts a single risk score (higher = higher risk of churn)."""
        return self.rsf.predict(X)