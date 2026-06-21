"""
Evaluation metrics specifically for Uplift Modeling.
"""
import numpy as np
import pandas as pd
from typing import Tuple

def compute_qini_curve(
    y_true: np.ndarray, 
    treatment: np.ndarray, 
    uplift_scores: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Computes the Qini curve and AUUC (Area Under the Uplift Curve).
    
    Returns:
        fractions: Array of population fractions (0 to 1).
        qini_scores: Array of Qini scores at each fraction.
        auuc: The Area Under the Qini Curve.
    """
    # Sort by predicted uplift (descending)
    df = pd.DataFrame({
        'y': y_true,
        't': treatment,
        'uplift': uplift_scores
    }).sort_values(by='uplift', ascending=False).reset_index(drop=True)
    
    n_total = len(df)
    n_treat_total = df['t'].sum()
    n_ctrl_total = n_total - n_treat_total
    
    # Cumulative sums
    cum_y = df['y'].cumsum()
    cum_t = df['t'].cumsum()
    cum_c = cum_y - cum_t # Cumulative control conversions (Wait, this is wrong. Let's fix the math)
    
    # Correct math for Qini:
    # We need cumulative conversions in treatment and control groups separately.
    # Since we sorted by uplift, the first 'k' people contain a mix of treated and control.
    # Actually, the standard way is to calculate the cumulative uplift at each decile.
    
    # Let's use the standard incremental approach:
    cum_y_t = (df['y'] * df['t']).cumsum()
    cum_y_c = (df['y'] * (1 - df['t'])).cumsum()
    cum_n_t = df['t'].cumsum()
    cum_n_c = (1 - df['t']).cumsum()
    
    # Avoid division by zero
    cum_n_t = np.where(cum_n_t == 0, 1, cum_n_t)
    cum_n_c = np.where(cum_n_c == 0, 1, cum_n_c)
    
    # Qini score at each point: (Y_t/N_t) - (Y_c/N_c)
    qini_scores = (cum_y_t / cum_n_t) - (cum_y_c / cum_n_c)
    
    # Normalize by total population to get the standard Qini curve shape
    fractions = np.arange(1, n_total + 1) / n_total
    
    # Calculate AUUC using the trapezoidal rule
    auuc = np.trapezoid(qini_scores, fractions)
    
    return fractions, qini_scores, auuc

def evaluate_uplift_model(
    y_true: np.ndarray, 
    treatment: np.ndarray, 
    uplift_scores: np.ndarray,
    n_bins: int = 10
) -> pd.DataFrame:
    """
    Evaluates the model by decile (standard business reporting format).
    """
    df = pd.DataFrame({
        'y': y_true,
        't': treatment,
        'uplift': uplift_scores
    })
    
    # Create deciles based on predicted uplift
    df['decile'] = pd.qcut(df['uplift'], q=n_bins, labels=False, duplicates='drop')
    
    # Calculate metrics per decile
    summary = df.groupby('decile').agg(
        count=('y', 'size'),
        treat_count=('t', 'sum'),
        ctrl_count=('t', lambda x: len(x) - x.sum()),
        treat_conv=('y', lambda x: x[df.loc[x.index, 't'] == 1].mean()),
        ctrl_conv=('y', lambda x: x[df.loc[x.index, 't'] == 0].mean())
    ).fillna(0)
    
    summary['uplift'] = summary['treat_conv'] - summary['ctrl_conv']
    summary['response_ratio'] = summary['treat_conv'] / summary['ctrl_conv'].replace(0, np.nan)
    
    return summary.reset_index()