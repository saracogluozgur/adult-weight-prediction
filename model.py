"""Feature engineering and regression pipeline for survey data."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, VotingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "WEIGHTLBTC_A"
BMI = "BMICAT_A"
HEIGHT = "HEIGHTTC_A"


class SurveyFeatures(TransformerMixin, BaseEstimator):
    """Learn which columns to retain from the training partition only."""

    def __init__(self, use_bmi=False):
        self.use_bmi = use_bmi

    def fit(self, X, y=None):
        excluded = (TARGET, "MAXWEIGHT_A", "NOWWGTPRG_A")
        self.columns_ = []
        for name, series in X.items():
            if name.upper() in {"HHX", "PPSU", "PSTRAT", "WTFA_A"}:
                continue
            if any(key in name.upper() for key in excluded):
                continue
            if "BMI" in name.upper() and (not self.use_bmi or name != BMI):
                continue
            if name not in (HEIGHT, BMI) and not pd.api.types.is_numeric_dtype(series):
                if series.nunique() > len(X) / 2:
                    continue
            self.columns_.append(name)
        return self

    def transform(self, X):
        frame = X[self.columns_].copy()
        height = pd.to_numeric(frame[HEIGHT], errors="coerce")
        frame[HEIGHT] = height.mask(height.isin([96, 97, 98, 99, 996, 997, 998, 999]))
        if self.use_bmi:
            labels = frame[BMI].astype(str).str.strip().str.lower()
            codes = pd.to_numeric(labels, errors="coerce").fillna(
                labels.map({"underweight": 1, "normal": 2, "normal weight": 2,
                            "overweight": 3, "obese": 4, "obesity": 4})
            )
            approx = codes.map({1: 16.5, 2: 21.7, 3: 27.5, 4: 35.0})
            frame[BMI] = codes.where(approx.notna()).map(
                {1: "under", 2: "normal", 3: "over", 4: "obese"}
            )
            frame["approx_bmi"] = approx
            frame["weight_proxy_lb"] = approx * frame[HEIGHT] ** 2 / 703
        for name in frame.select_dtypes(exclude=np.number):
            frame[name] = frame[name].map(lambda v: np.nan if pd.isna(v) else str(v))
        return frame


def build_model(use_bmi=False):
    numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    categorical = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    )
    preprocess = ColumnTransformer([
        ("numeric", numeric, make_column_selector(dtype_include=np.number)),
        ("categories", categorical, make_column_selector(dtype_exclude=np.number)),
    ])
    boosting = GradientBoostingRegressor(
        n_estimators=500, learning_rate=0.05, max_depth=3, subsample=0.8,
        min_samples_leaf=25, random_state=42,
    )
    forest = RandomForestRegressor(
        n_estimators=200, max_depth=10, min_samples_leaf=10, random_state=42,
    )
    ensemble = VotingRegressor(
        [("boosting", boosting), ("forest", forest), ("ridge", Ridge(alpha=5.0))],
        weights=[0.6, 0.2, 0.2],
    )
    return make_pipeline(SurveyFeatures(use_bmi), preprocess, ensemble)
