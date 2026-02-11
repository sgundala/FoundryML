import os
import numpy as np
import pandas as pd

from .config import ExperimentConfig
from .train import split_xy, train_pipeline
from .evaluate import evaluate
from .save import save_artifacts
from .registry import get_stage, promote_stage


DEMO_DATA_PATH = os.path.join("data", "demo", "demo_airbnb.csv")


def _make_demo_df(n: int = 600, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    room_types = ["Entire home/apt", "Private room", "Shared room"]
    neigh_groups = ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"]
    instant_bookable = ["t", "f"]
    host_verified = ["t", "f"]
    cancellation_policy = ["flexible", "moderate", "strict"]

    df = pd.DataFrame({
        "accommodates": rng.integers(1, 8, size=n),
        "bedrooms": rng.integers(0, 5, size=n),
        "bathrooms": rng.integers(1, 4, size=n),
        "minimum nights": rng.integers(1, 15, size=n),

        "room type": rng.choice(room_types, size=n, replace=True),
        "neighbourhood group": rng.choice(neigh_groups, size=n, replace=True),
        "instant_bookable": rng.choice(instant_bookable, size=n, replace=True),
        "host_identity_verified": rng.choice(host_verified, size=n, replace=True),
        "cancellation_policy": rng.choice(cancellation_policy, size=n, replace=True),
    })

    # Synthetic price signal (just to make the demo model behave reasonably)
    base = (
        60
        + 25 * df["bedrooms"]
        + 18 * df["bathrooms"]
        + 10 * df["accommodates"]
        - 1.5 * df["minimum nights"]
    )

    room_bonus = df["room type"].map({
        "Entire home/apt": 70,
        "Private room": 20,
        "Shared room": 0
    }).astype(float)

    neigh_bonus = df["neighbourhood group"].map({
        "Manhattan": 90,
        "Brooklyn": 55,
        "Queens": 35,
        "Bronx": 20,
        "Staten Island": 15
    }).astype(float)

    inst_bonus = (df["instant_bookable"] == "t").astype(float) * 8

    noise = rng.normal(0, 25, size=n)
    price = (base + room_bonus + neigh_bonus + inst_bonus + noise).clip(min=30)

    df["price"] = price
    return df


def ensure_demo_data(path: str = DEMO_DATA_PATH) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path):
        df = _make_demo_df()
        df.to_csv(path, index=False)
    return path


def bootstrap_demo_
