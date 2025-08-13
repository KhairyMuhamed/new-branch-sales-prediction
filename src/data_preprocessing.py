from __future__ import annotations
import pandas as pd
import numpy as np

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Standardize column names
    df.columns = [c.strip().lower().replace(' ', '_') for c in df.columns]
    # Replace obvious text 'yes'/'no' with 1/0
    for c in df.columns:
        if df[c].dtype == object:
            if set(df[c].dropna().astype(str).str.lower().unique()).issubset({'yes','no'}):
                df[c] = df[c].str.lower().map({'yes':1,'no':0})
    # Fill numeric NaNs with median
    num_cols = df.select_dtypes(include=[np.number]).columns
    for c in num_cols:
        df[c] = df[c].fillna(df[c].median())
    # Fill categorical NaNs with mode
    cat_cols = df.select_dtypes(exclude=[np.number]).columns
    for c in cat_cols:
        if df[c].isna().any():
            df[c] = df[c].fillna(df[c].mode().iloc[0])
    return df
