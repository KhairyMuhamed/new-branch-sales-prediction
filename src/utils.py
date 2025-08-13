from __future__ import annotations
import pandas as pd
from typing import List, Tuple
from pathlib import Path

NUMERIC_MONTHS = ['jan','feb','mar','apr','may','jun','jul','aug','sep','oct','nov','dec']

def load_dataset(path: str|Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df

def select_feature_columns(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    # Target: total_pieces_sold if exists, else sum of months
    if 'total_peices_saled' in df.columns:
        y = df['total_peices_saled']
    else:
        months = [c for c in NUMERIC_MONTHS if c in df.columns]
        y = df[months].sum(axis=1)
    # Basic numeric + encoded categoricals will be handled in pipeline
    X = df.drop(columns=[c for c in ['total_peices_saled'] if c in df.columns], errors='ignore')
    return X, y
