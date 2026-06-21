"""
Synthetic Data Generator for Survival Analysis.
Generates time-to-event data with right-censoring to simulate SaaS/Telecom churn.
"""
import numpy as np
import pandas as pd
from pathlib import Path

def generate_survival_dataset(n_samples: int = 20000, random_state: int = 42) -> pd.DataFrame:
    """
    Generates a synthetic customer churn dataset with survival times and censoring.
    """
    np.random.seed(random_state)
    
    # 1. Generate Features (Covariates)
    # Higher tier = stickier product
    tier = np.random.choice(['Basic', 'Pro', 'Enterprise'], n_samples, p=[0.5, 0.3, 0.2])
    
    # Usage metrics
    monthly_active_hours = np.random.exponential(20, n_samples).clip(0, 150)
    support_tickets_30d = np.random.poisson(1.5, n_samples)
    days_since_last_login = np.random.exponential(5, n_samples).clip(0, 60)
    
    # Contract type
    is_annual_contract = np.random.binomial(1, 0.4, n_samples)
    
    df = pd.DataFrame({
        'tier': tier,
        'monthly_active_hours': monthly_active_hours,
        'support_tickets_30d': support_tickets_30d,
        'days_since_last_login': days_since_last_login,
        'is_annual_contract': is_annual_contract
    })
    
    # 2. Simulate True Hazard / Survival Time
    # We use an Accelerated Failure Time (AFT) conceptual approach to generate the raw durations.
    # Base survival time (in days) drawn from a Weibull-like distribution
    base_scale = 180 # Roughly 6 months base lifespan
    
    # Covariate effects on survival time (multiplicative)
    # Higher tier increases survival time
    tier_effect = np.where(df['tier'] == 'Enterprise', 2.5, 
                  np.where(df['tier'] == 'Pro', 1.5, 1.0))
    
    # High usage increases survival time
    usage_effect = 1 + (df['monthly_active_hours'] / 50)
    
    # Support tickets decrease survival time (frustration)
    ticket_effect = np.exp(-0.2 * df['support_tickets_30d'])
    
    # Days since last login drastically decreases survival time
    login_effect = np.exp(-0.05 * df['days_since_last_login'])
    
    # Annual contracts lock people in (increases observed survival time)
    contract_effect = 1 + (df['is_annual_contract'] * 1.5)
    
    # Calculate individual scale parameter
    individual_scale = base_scale * tier_effect * usage_effect * ticket_effect * login_effect * contract_effect
    
    # Generate raw churn times (using Exponential distribution for simplicity, scaled by individual factors)
    raw_churn_time = np.random.exponential(individual_scale)
    
    # 3. Simulate Censoring
    # We simulate an "observation window" (e.g., we only observe customers for up to 365 days)
    # Or they might just randomly drop off our radar (random censoring)
    max_observation_time = 365 
    random_censor_time = np.random.uniform(100, 400, n_samples)
    
    # The actual observed time is the minimum of churn time or censor time
    observed_time = np.minimum(raw_churn_time, max_observation_time, random_censor_time)
    
    # Event occurred (1) if they churned before being censored
    event_occurred = (raw_churn_time <= observed_time).astype(int)
    
    # 4. Assemble Final DataFrame
    final_df = pd.DataFrame({
        'tier': df['tier'],
        'monthly_active_hours': df['monthly_active_hours'],
        'support_tickets_30d': df['support_tickets_30d'],
        'days_since_last_login': df['days_since_last_login'],
        'is_annual_contract': df['is_annual_contract'],
        'duration_days': observed_time.astype(int),
        'churned': event_occurred, # 1 = Event (Churn), 0 = Censored
        # Ground truth (never use in training)
        'true_raw_churn_time': raw_churn_time.astype(int)
    })
    
    return final_df

if __name__ == "__main__":
    print("Generating synthetic survival dataset...")
    df = generate_survival_dataset(n_samples=20000)
    
    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output_path = output_dir / "synthetic_survival_churn.csv"
    df.to_csv(output_path, index=False)
    
    print(f"Dataset generated and saved to {output_path}")
    print(f"Total Customers: {len(df)}")
    print(f"Observed Churns (Events): {df['churned'].sum()} ({df['churned'].mean()*100:.1f}%)")
    print(f"Censored (Still Active): {(df['churned'] == 0).sum()} ({(df['churned'] == 0).mean()*100:.1f}%)")
    print(f"Median Observed Duration: {df['duration_days'].median():.0f} days")