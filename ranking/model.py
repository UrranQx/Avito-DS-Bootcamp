"""Одинаковые признаки и бюджет CatBoost для экспериментов 03–06."""

from hashlib import sha256

import catboost
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRanker, CatBoostRegressor, Pool


EXTRA_TYPES = {
    "price": "float64", "item_age_days": "float64", "category": "string", "location_id": "string",
}
CAT_FEATURES = ["category", "location_id"]
TEXT_FEATURES = ["pctr", "price", "item_age_days", *CAT_FEATURES, "query_coverage"]
HISTORY = ["user_history_present", "user_item_views_7d", "price_vs_user_logcat_median_7d"]
FEATURES = TEXT_FEATURES + HISTORY
RULE = "Текст + просмотр + цена"
PARAMS = dict(
    iterations=150, depth=6, learning_rate=0.08, random_seed=42, task_type="CPU",
    verbose=False, allow_writing_files=False,
)
LOSSES = {
    "YetiRank": "YetiRank:mode=NDCG;top=10;dcg_type=Base;dcg_denominator=LogPosition",
    "QuerySoftMax": "QuerySoftMax",
    "RMSE": "RMSE",
    "RMSE / IDCG": "RMSE",
    "Logloss": "Logloss",
    "MultiClass": "MultiClass",
}


def idcg10(rows):
    """Идеальный DCG на выдачу, включая нули для поисков без действий."""
    ordered = rows[["search_id", "target"]].sort_values("target", ascending=False)
    rank = ordered.groupby("search_id", sort=False).cumcount() + 1
    gain = ordered.target.where(rank <= 10, 0) / np.log2(rank + 1)
    return gain.groupby(ordered.search_id, sort=False).sum().rename("IDCG@10")


def training_target(rows, objective):
    if objective == "RMSE / IDCG":
        ideal = rows.search_id.map(idcg10(rows))
        # У целиком нулевой выдачи все метки нулевые и после нормировки.
        return rows.target / ideal.mask(ideal.eq(0), 1.0)
    if objective == "Logloss":
        return rows.target.gt(0).astype("int8")
    return rows.target


def fit_model(rows, objective="YetiRank", features=FEATURES, *, cache_dir=None):
    """rows содержит только обучение. Кэшируем повторяемый YetiRank по содержимому."""
    if objective in ("YetiRank", "QuerySoftMax"):
        estimator = CatBoostRanker
    elif objective in ("Logloss", "MultiClass"):
        estimator = CatBoostClassifier
    else:
        estimator = CatBoostRegressor
    model = estimator(loss_function=LOSSES[objective], **PARAMS)
    x = rows[features]
    y = training_target(rows, objective)
    groups = rows.search_id if estimator is CatBoostRanker else None
    path = None
    if cache_dir is not None and objective == "YetiRank":
        key = (catboost.__version__, model.get_params(), CAT_FEATURES, features, x.dtypes.tolist())
        digest = sha256(repr(key).encode())
        hashes = pd.util.hash_pandas_object(rows[["search_id", "target", *features]], index=False)
        digest.update(hashes.to_numpy().tobytes())
        path = cache_dir / (digest.hexdigest() + ".cbm")
        if path.is_file():
            return model.load_model(str(path))
    model.fit(Pool(x, label=y, group_id=groups, cat_features=CAT_FEATURES))
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        model.save_model(str(path))
    return model


def predict_scores(model, rows):
    x = rows[model.feature_names_]
    if isinstance(model, CatBoostClassifier):
        # Для классов 0/1 это P(1), для 0/1/3 — P(1) + 3 P(3).
        return model.predict_proba(x) @ np.asarray(model.classes_, dtype=float)
    return model.predict(x)
