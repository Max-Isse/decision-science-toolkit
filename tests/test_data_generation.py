import sys
from pathlib import Path

# Add src and data to path for testing
sys.path.append(str(Path(__file__).resolve().parent.parent / "data"))

import pytest
import pandas as pd
from generate_synthetic_data import generate_uplift_dataset

def test_dataset_shape_and_columns():
    """Ensure the dataset has the expected shape and columns."""
    df = generate_uplift_dataset(n_samples=1000)
    assert df.shape[0] == 1000
    
    expected_cols = {'age', 'income', 'tenure_months', 'engagement_score', 
                     'past_purchases', 'device_type', 'treatment', 'conversion',
                     'true_p_base', 'true_tau', 'y0', 'y1'}
    assert set(df.columns) == expected_cols

def test_treatment_assignment_is_balanced():
    """Ensure the A/B split is roughly 50/50."""
    df = generate_uplift_dataset(n_samples=10000)
    treatment_rate = df['treatment'].mean()
    assert 0.48 <= treatment_rate <= 0.52, f"Treatment rate {treatment_rate} is not ~50%"

def test_uplift_exists():
    """Ensure there is actually a difference between treatment and control."""
    df = generate_uplift_dataset(n_samples=20000)
    
    ctrl_conv = df[df['treatment'] == 0]['conversion'].mean()
    treat_conv = df[df['treatment'] == 1]['conversion'].mean()
    
    # The treatment should have a positive overall lift due to the persuadables
    assert treat_conv > ctrl_conv, "Treatment conversion should be higher than control"
    
    # Check that true tau has variance (we actually simulated different segments)
    assert df['true_tau'].std() > 0.01, "True uplift (tau) should have variance across segments"