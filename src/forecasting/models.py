"""
Forecasting Modeling Engine.
Implements Inferential (Prophet) and Predictive (LightGBM Quantile) models.
"""
import pandas as pd
import numpy as np
import lightgbm as lgb
from prophet import Prophet
from typing import Tuple, Dict

class ForecastingEngine:
    def __init__(self):
        self.lgb_models = {} # Stores point, lower, and upper models
        self.prophet_model = None
        self.feature_cols = None
        
    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Creates time-series features (lags, rolling windows, date parts)."""
        df = df.copy()
        df = df.sort_values('date')
        
        # Date features
        df['day_of_week'] = df['date'].dt.dayofweek
        df['month'] = df['date'].dt.month
        df['day_of_year'] = df['date'].dt.dayofyear
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        
        # Lags (Past demand is the best predictor of future demand)
        for lag in [1, 7, 14, 21, 28]:
            df[f'lag_{lag}'] = df['demand'].shift(lag)
            
        # Rolling windows (Captures recent momentum and volatility)
        for window in [7, 14, 28]:
            df[f'rolling_mean_{window}'] = df['demand'].shift(1).rolling(window=window).mean()
            df[f'rolling_std_{window}'] = df['demand'].shift(1).rolling(window=window).std()
            
        return df

    def fit_prophet(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fits Prophet for inferential time series decomposition."""
        print("Fitting Prophet Model...")
        prophet_df = df[['date', 'demand']].rename(columns={'date': 'ds', 'demand': 'y'})
        
        m = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)
        m.fit(prophet_df)
        self.prophet_model = m
        
        # Extract components for insights
        future = m.make_future_dataframe(periods=0)
        forecast = m.predict(future)
        return forecast[['ds', 'trend', 'yearly', 'weekly', 'additive_terms']]

    def fit_lightgbm(self, df: pd.DataFrame) -> 'ForecastingEngine':
        """Fits LightGBM using Quantile Regression for probabilistic forecasts."""
        print("Fitting LightGBM Models (Point, Lower Bound, Upper Bound)...")
        
        # Drop rows with NaNs created by lagging
        df_clean = df.dropna()
        X = df_clean[self.feature_cols]
        y = df_clean['demand']
        
        # Train 3 models: Median (0.5), Lower 90% bound (0.05), Upper 90% bound (0.95)
        quantiles = {'point': 0.5, 'lower': 0.05, 'upper': 0.95}
        
        for name, alpha in quantiles.items():
            params = {
                'objective': 'quantile',
                'alpha': alpha,
                'metric': 'quantile',
                'learning_rate': 0.05,
                'num_leaves': 31,
                'feature_fraction': 0.8,
                'bagging_fraction': 0.8,
                'bagging_freq': 5,
                'verbose': -1,
                'seed': 42
            }
            
            # Time-based validation split (last 10% of training data)
            val_size = int(len(X) * 0.1)
            X_train, X_val = X.iloc[:-val_size], X.iloc[-val_size:]
            y_train, y_val = y.iloc[:-val_size], y.iloc[-val_size:]
            
            train_data = lgb.Dataset(X_train, label=y_train)
            val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
            
            model = lgb.train(
                params,
                train_data,
                valid_sets=[val_data],
                num_boost_round=500,
                callbacks=[lgb.early_stopping(10), lgb.log_evaluation(0)]
            )
            self.lgb_models[name] = model
            
        return self

    def predict_lightgbm(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predicts point and interval forecasts using the trained LightGBM models."""
        X = df[self.feature_cols]
        
        preds = pd.DataFrame(index=df.index)
        preds['point_forecast'] = self.lgb_models['point'].predict(X)
        preds['lower_bound'] = self.lgb_models['lower'].predict(X)
        preds['upper_bound'] = self.lgb_models['upper'].predict(X)
        
        # Demand cannot be negative
        preds['lower_bound'] = np.maximum(preds['lower_bound'], 0)
        preds['point_forecast'] = np.maximum(preds['point_forecast'], 0)
        
        return preds