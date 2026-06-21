"""
Propensity and Uplift Modeling Engine.
Implements a T-Learner (Two-Model) approach using XGBoost.
"""
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from typing import Tuple, Dict, Any

class PropensityUpliftEngine:
    """
    A T-Learner implementation for uplift modeling.
    Trains two separate models: one for the treatment group, one for the control group.
    """
    def __init__(self, model_params: Dict[str, Any] = None):
        self.model_params = model_params or {
            'n_estimators': 200,
            'max_depth': 5,
            'learning_rate': 0.05,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'eval_metric': 'logloss',
            'use_label_encoder': False,
            'random_state': 42
        }
        self.model_treat = None
        self.model_ctrl = None
        self.feature_names = None

    def fit(self, X: pd.DataFrame, y: pd.Series, treatment: pd.Series) -> 'PropensityUpliftEngine':
        """
        Fits the T-Learner models.
        """
        self.feature_names = X.columns.tolist()
        
        # Split data by treatment assignment
        X_treat, y_treat = X[treatment == 1], y[treatment == 1]
        X_ctrl, y_ctrl = X[treatment == 0], y[treatment == 0]
        
        print(f"Fitting Treatment Model (N={len(X_treat)})...")
        self.model_treat = xgb.XGBClassifier(**self.model_params)
        self.model_treat.fit(X_treat, y_treat)
        
        print(f"Fitting Control Model (N={len(X_ctrl)})...")
        self.model_ctrl = xgb.XGBClassifier(**self.model_params)
        self.model_ctrl.fit(X_ctrl, y_ctrl)
        
        return self

    def predict_propensity(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predicts the baseline probability of conversion (Propensity).
        Uses the control model as the baseline.
        """
        if self.model_ctrl is None:
            raise ValueError("Model not fitted yet.")
        return self.model_ctrl.predict_proba(X)[:, 1]

    def predict_uplift(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predicts the Individual Treatment Effect (Uplift / CATE).
        Uplift = P(Y=1 | X, T=1) - P(Y=1 | X, T=0)
        """
        if self.model_treat is None or self.model_ctrl is None:
            raise ValueError("Model not fitted yet.")
            
        prob_treat = self.model_treat.predict_proba(X)[:, 1]
        prob_ctrl = self.model_ctrl.predict_proba(X)[:, 1]
        
        uplift = prob_treat - prob_ctrl
        return uplift

    def get_feature_importance(self) -> pd.DataFrame:
        """Returns averaged feature importance from both models."""
        imp_treat = self.model_treat.feature_importances_
        imp_ctrl = self.model_ctrl.feature_importances_
        avg_imp = (imp_treat + imp_ctrl) / 2
        
        return pd.DataFrame({
            'feature': self.feature_names,
            'importance': avg_imp
        }).sort_values(by='importance', ascending=False)