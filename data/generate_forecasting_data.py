"""
Synthetic Data Generator for Time Series Forecasting.
Generates daily retail demand with trend, seasonality, and exogenous drivers.
"""
import numpy as np
import pandas as pd
from pathlib import Path

def generate_forecasting_dataset(days: int = 730, random_state: int = 42) -> pd.DataFrame:
    """
    Generates 2 years of daily retail demand data.
    """
    np.random.seed(random_state)
    
    dates = pd.date_range(start='2023-01-01', periods=days, freq='D')
    
    # 1. Trend (Slow growth over 2 years)
    trend = np.linspace(100, 150, days)
    
    # 2. Seasonality
    # Yearly: Peak in Q4 (holiday season)
    yearly_season = 20 * np.sin(2 * np.pi * dates.dayofyear / 365.25 - np.pi/2)
    # Weekly: Lower on weekends
    weekly_season = np.where(dates.dayofweek >= 5, -15, 5)
    
    # 3. Exogenous Variables
    # Price: Random walk around $20
    price = 20 + np.cumsum(np.random.normal(0, 0.5, days)).clip(-10, 10)
    
    # Marketing Spend: Base exponential spend with random 5% chance of a massive campaign
    marketing = np.random.exponential(500, days)
    marketing = np.where(np.random.rand(days) < 0.05, marketing * 5, marketing) 
    
    # Holidays (Major US holidays)
    is_holiday = dates.isin(pd.date_range('2023-12-25', periods=1)).astype(int) | \
                 dates.isin(pd.date_range('2023-11-23', periods=1)).astype(int) | \
                 dates.isin(pd.date_range('2023-07-04', periods=1)).astype(int)
    holiday_effect = is_holiday * 40
    
    # 4. Combine into Base Demand
    base_demand = trend + yearly_season + weekly_season + holiday_effect
    
    # Price elasticity (higher price -> lower demand)
    price_effect = -2.0 * (price - 20)
    
    # Marketing effect (diminishing returns)
    marketing_effect = 0.02 * np.sqrt(marketing)
    
    # Random noise (unpredictable daily shocks)
    noise = np.random.normal(0, 10, days)
    
    # Final Demand
    demand = base_demand + price_effect + marketing_effect + noise
    demand = np.maximum(demand, 0).astype(int) # Demand can't be negative
    
    df = pd.DataFrame({
        'date': dates,
        'demand': demand,
        'price': price.round(2),
        'marketing_spend': marketing.round(2),
        'is_holiday': is_holiday
    })
    
    return df

if __name__ == "__main__":
    print("Generating synthetic forecasting dataset...")
    df = generate_forecasting_dataset(days=730)
    
    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output_path = output_dir / "synthetic_retail_forecasting.csv"
    df.to_csv(output_path, index=False)
    print(f"Dataset generated and saved to {output_path}")
    print(f"Date Range: {df['date'].min()} to {df['date'].max()}")
    print(f"Average Daily Demand: {df['demand'].mean():.1f} units")