from __future__ import annotations
import pandas as pd
import numpy as np

MONTHS = ['jan','feb','mar','apr','may','jun','jul','aug','sep','oct','nov','dec']

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Sum months if available
    found_months = [m for m in MONTHS if m in df.columns]
    if found_months:
        df['sum_months'] = df[found_months].sum(axis=1)
        df['avg_months'] = df[found_months].mean(axis=1)
        df['std_months'] = df[found_months].std(axis=1)
        # seasonal groups
        winter = [m for m in ['dec','jan','feb'] if m in df.columns]
        summer = [m for m in ['jun','jul','aug'] if m in df.columns]
        if winter:
            df['winter_ratio'] = df[winter].sum(axis=1) / df['sum_months'].replace(0, 1)
        if summer:
            df['summer_ratio'] = df[summer].sum(axis=1) / df['sum_months'].replace(0, 1)
    # Simple ratios if areas exist
    if 'display_area' in df.columns and 'sum_months' in df.columns:
        df['sales_per_display_m'] = df['sum_months'] / df['display_area'].replace(0, 1)
    return df
