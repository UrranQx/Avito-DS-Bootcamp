"""Параметры CatBoost, функции потерь и обучение моделей."""

from hashlib import sha256
from pathlib import Path

import catboost
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRanker, CatBoostRegressor, Pool

from .validation import idcg10

EXTRA_TYPES = {
    "price": "float64",
    "item_age_days": "float64",
    "category": "string",
    "location_id": "string",
}
CAT_FEATURES = ["category", "location_id"]
TABULAR_FEATURES = ["pctr", "price", "item_age_days", *CAT_FEATURES]
TEXT_FEATURES = [*TABULAR_FEATURES, "query_coverage"]
HISTORY = [
    "user_history_present",
    "user_item_views_7d",
    "price_vs_user_logcat_median_7d",
]
FEATURES = TEXT_FEATURES + HISTORY
PARAMS = {
    "iterations": 150,
    "depth": 6,
    "learning_rate": 0.08,
    "random_seed": 42,
    "task_type": "CPU",
    "verbose": False,
    "allow_writing_files": False,
}
LOSSES = {
    "YetiRank": "YetiRank:mode=NDCG;top=10;dcg_type=Base;dcg_denominator=LogPosition",
    "QuerySoftMax": "QuerySoftMax",
    "RMSE": "RMSE",
    "RMSE / IDCG": "RMSE",
    "Logloss": "Logloss",
    "MultiClass": "MultiClass",
}


def training_target(rows: pd.DataFrame, objective: str) -> pd.Series:
    if objective == "RMSE / IDCG":
        ideal = rows.search_id.map(idcg10(rows))
        # У целиком нулевой выдачи все метки нулевые и после нормировки.
        return rows.target / ideal.mask(ideal.eq(0), 1.0)
    if objective == "Logloss":
        return rows.target.gt(0).astype("int8")
    return rows.target


def _cache_name(model, rows: pd.DataFrame, features: list[str]) -> str:
    key = (
        catboost.__version__,
        model.get_params(),
        CAT_FEATURES,
        features,
        rows[features].dtypes.tolist(),
    )
    digest = sha256(repr(key).encode())
    hashes = pd.util.hash_pandas_object(
        rows[["search_id", "target", *features]], index=False
    )
    digest.update(hashes.to_numpy().tobytes())
    return digest.hexdigest() + ".cbm"


def fit_model(
    rows: pd.DataFrame,
    objective: str = "YetiRank",
    features: list[str] = FEATURES,
    *,
    cache_dir: Path | None = None,
    **overrides,
):
    """Обучает модель на rows или загружает её по параметрам, признакам и меткам."""
    if objective in ("YetiRank", "QuerySoftMax"):
        estimator = CatBoostRanker
    elif objective in ("Logloss", "MultiClass"):
        estimator = CatBoostClassifier
    else:
        estimator = CatBoostRegressor
    model = estimator(loss_function=LOSSES[objective], **(PARAMS | overrides))
    path = None
    if cache_dir is not None and objective in ("YetiRank", "Logloss"):
        path = cache_dir / _cache_name(model, rows, features)
        if path.is_file():
            return model.load_model(str(path))
    pool = Pool(
        rows[features],
        label=training_target(rows, objective),
        group_id=rows.search_id if estimator is CatBoostRanker else None,
        cat_features=CAT_FEATURES,
    )
    model.fit(pool)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        model.save_model(str(path))
    return model


def predict_scores(model, rows: pd.DataFrame) -> np.ndarray:
    x = rows[model.feature_names_]
    if isinstance(model, CatBoostClassifier):
        # Ожидаемый вес равен P(1) для меток 0/1 и P(1) + 3 * P(3) для 0/1/3.
        return model.predict_proba(x) @ np.asarray(model.classes_, dtype=float)
    return model.predict(x)
