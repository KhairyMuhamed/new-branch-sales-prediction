from __future__ import annotations
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
import joblib

from .data_preprocessing import clean_data
from .feature_engineering import engineer_features
from .utils import load_dataset, select_feature_columns

RANDOM_STATE = 42

def build_pipeline(df: pd.DataFrame) -> Pipeline:
    # Identify column types
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
        ]
    )
    model = Lasso(alpha=0.001, random_state=RANDOM_STATE, max_iter=10000)
    pipe = Pipeline(steps=[('prep', preprocessor),
                          ('model', model)])
    return pipe

def train_and_evaluate(csv_path: str, model_out: str = 'models/lasso_model.pkl') -> dict:
    raw = load_dataset(csv_path)
    df = clean_data(raw)
    df = engineer_features(df)
    X, y = select_feature_columns(df)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                        random_state=RANDOM_STATE)

    pipe = build_pipeline(X_train)
    pipe.fit(X_train, y_train)

    preds = pipe.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = mean_squared_error(y_test, preds, squared=False)
    r2 = r2_score(y_test, preds)

    # Save model
    joblib.dump(pipe, model_out)

    return {'mae': float(mae), 'rmse': float(rmse), 'r2': float(r2), 'n_train': len(X_train), 'n_test': len(X_test)}
