import pandas as pd
from catboost import CatBoostRanker, CatBoostRegressor, Pool

from .features import CATEGORICAL_COLUMNS, FEATURE_SETS
from .validation import VALIDATION_DAYS, ideal_dcg, metrics_by_search, split_by_day, summarize


RANKING_LOSS = "YetiRank:mode=NDCG;top=10;dcg_type=Base;dcg_denominator=LogPosition"
OBJECTIVES = ("ranker", "normalized_regression")
DEFAULT_ITERATIONS = 300


def fit_model(rows, features, objective, iterations=DEFAULT_ITERATIONS):
    ideal_by_row = rows["search_id"].map(ideal_dcg(rows))
    active = rows.loc[ideal_by_row.gt(0)].sort_values("search_id", kind="stable")
    labels = active["target"]
    params = {
        "iterations": iterations,
        "depth": 6,
        "learning_rate": 0.08,
        "random_seed": 42,
        "verbose": False,
        "allow_writing_files": False,
    }
    if objective == "ranker":
        model = CatBoostRanker(loss_function=RANKING_LOSS, **params)
        group_id = active["search_id"]
    elif objective == "normalized_regression":
        model = CatBoostRegressor(loss_function="RMSE", **params)
        labels = labels / ideal_by_row.loc[active.index]
        group_id = None
    else:
        raise ValueError(f"Unknown objective: {objective}")

    pool = Pool(
        features.loc[active.index],
        label=labels,
        group_id=group_id,
        cat_features=CATEGORICAL_COLUMNS,
    )
    return model.fit(pool)


def validate_models(rows, features, experiments, *, iterations=DEFAULT_ITERATIONS, segments=None):
    results = []
    for day in VALIDATION_DAYS:
        train, valid = split_by_day(rows, day)
        for name, (objective, feature_set) in experiments.items():
            columns = FEATURE_SETS[feature_set]
            model = fit_model(train, features[columns], objective, iterations=iterations)
            predicted = model.predict(features.loc[valid.index, columns])
            metrics = metrics_by_search(valid, predicted)
            run = {"day": day, "experiment": name}
            results.append({**run, "segment": "all", **summarize(metrics)})
            if segments is not None:
                for segment, bucket in metrics.groupby(segments, sort=False):
                    results.append({**run, "segment": segment, **summarize(bucket)})
    return pd.DataFrame(results)
