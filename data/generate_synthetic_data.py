"""
Synthetic Data Generator for Uplift Modeling.
Generates a dataset with known ground-truth treatment effects to allow 
rigorous evaluation of causal machine learning models.
"""
import numpy as np
import pandas as pd
from pathlib import Path

def generate_uplift_dataset(n_samples: int = 50000, random_state: int = 42) -> pd.DataFrame:
    """
    Generates a synthetic marketing dataset with known Individual Treatment Effects (ITE).
    
    Segments simulated:
    1. Persuadables: High base prob, high positive uplift.
    2. Sure Things: High base prob, zero uplift (would buy anyway).
    3. Lost Causes: Low base prob, zero uplift (won't buy regardless).
    4. Sleeping Dogs: Low base prob, negative uplift (treatment annoys them).
    """
    np.random.seed(random_state)
    
    # 1. Generate Features (Covariates)
    age = np.random.normal(40, 12, n_samples).clip(18, 80)
    income = np.random.lognormal(10.5, 0.8, n_samples).clip(20000, 200000)
    tenure_months = np.random.exponential(24, n_samples).clip(1, 120)
    engagement_score = np.random.beta(2, 5, n_samples) # Skewed towards lower engagement
    past_purchases = np.random.poisson(2, n_samples)
    
    # Categorical feature: Device Type
    device_type = np.random.choice(['Mobile', 'Desktop', 'Tablet'], n_samples, p=[0.6, 0.3, 0.1])
    
    df = pd.DataFrame({
        'age': age,
        'income': income,
        'tenure_months': tenure_months,
        'engagement_score': engagement_score,
        'past_purchases': past_purchases,
        'device_type': device_type
    })
    
    # 2. Define the True Base Conversion Probability (P(Y=1 | T=0))
    # Logistic function to map features to [0, 1]
    logit_base = (
        -2.0 
        + 0.03 * (age - 40) 
        + 0.00001 * (income - 50000) 
        + 0.05 * tenure_months 
        + 3.0 * engagement_score 
        + 0.2 * past_purchases
    )
    # Add device type effect
    logit_base += np.where(df['device_type'] == 'Desktop', 0.5, 0.0)
    
    p_base = 1 / (1 + np.exp(-logit_base))
    
    # 3. Define the True Treatment Effect (Uplift / CATE)
    # We will make uplift dependent on engagement and tenure.
    # Low engagement + medium tenure = highly persuadable.
    # Very high engagement = sure things (no uplift).
    # Very low tenure = sleeping dogs (negative uplift).
    
    tau = np.zeros(n_samples)
    
    # Persuadables: Medium engagement, some tenure
    persuadable_mask = (df['engagement_score'] > 0.2) & (df['engagement_score'] < 0.6) & (df['tenure_months'] > 6)
    tau[persuadable_mask] = 0.25 
    
    # Sure Things: High engagement (they will buy anyway, coupon is wasted)
    sure_thing_mask = df['engagement_score'] >= 0.6
    tau[sure_thing_mask] = 0.0 
    
    # Sleeping Dogs: Very low tenure, low engagement (email annoys them)
    sleeping_dog_mask = (df['tenure_months'] < 3) & (df['engagement_score'] < 0.2)
    tau[sleeping_dog_mask] = -0.15 
    
    # Lost Causes: Everyone else gets a tiny or zero uplift
    lost_cause_mask = ~persuadable_mask & ~sure_thing_mask & ~sleeping_dog_mask
    tau[lost_cause_mask] = 0.02 
    
    # 4. Calculate True Probabilities with Treatment
    p_treat = np.clip(p_base + tau, 0.01, 0.99)
    
    # 5. Simulate Potential Outcomes (Rubin Causal Model)
    y0 = np.random.binomial(1, p_base)
    y1 = np.random.binomial(1, p_treat)
    
    # 6. Assign Treatment (Randomized A/B Test, 50/50 split)
    treatment = np.random.binomial(1, 0.5, n_samples)
    
    # 7. Observed Outcome
    y_obs = treatment * y1 + (1 - treatment) * y0
    
    # 8. Assemble Final DataFrame
    final_df = pd.DataFrame({
        'age': df['age'],
        'income': df['income'],
        'tenure_months': df['tenure_months'],
        'engagement_score': df['engagement_score'],
        'past_purchases': df['past_purchases'],
        'device_type': df['device_type'],
        'treatment': treatment,
        'conversion': y_obs.astype(int),
        # Ground truth columns for evaluation (NEVER use these in training!)
        'true_p_base': p_base,
        'true_tau': tau,
        'y0': y0,
        'y1': y1
    })
    
    return final_df

if __name__ == "__main__":
    print("Generating synthetic uplift dataset...")
    df = generate_uplift_dataset(n_samples=50000)
    
    # Save to processed directory
    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output_path = output_dir / "synthetic_marketing_uplift.csv"
    df.to_csv(output_path, index=False)
    print(f"Dataset generated and saved to {output_path}")
    print(f"Conversion rate (Control): {df[df['treatment']==0]['conversion'].mean():.3f}")
    print(f"Conversion rate (Treatment): {df[df['treatment']==1]['conversion'].mean():.3f}")
    print(f"Average True Uplift (CATE): {df['true_tau'].mean():.3f}")