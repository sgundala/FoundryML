from dataclasses import dataclass
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

@dataclass
class FeatureInfo:
    numeric: list[str]
    categorical: list[str]

def infer_feature_types(X: pd.DataFrame) -> FeatureInfo:
    numeric = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    return FeatureInfo(numeric=numeric, categorical=categorical)

def build_preprocessor(feature_info: FeatureInfo) -> ColumnTransformer:
    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, feature_info.numeric),
            ("cat", cat_pipe, feature_info.categorical),
        ],
        remainder="drop",
    )
