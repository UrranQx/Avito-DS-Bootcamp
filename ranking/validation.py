"""Разбиение по дням и расчёт NDCG@10 для каждой выдачи."""

import numpy as np
import pandas as pd

from .features import normalize_query

VALIDATION_DAYS = (3, 4)
_DISCOUNTS = 1.0 / np.log2(np.arange(2, 12))


def training_rows(rows: pd.DataFrame, last_day: int) -> pd.DataFrame:
    """Для парного ранжирования оставляем целиком выдачи с действием."""
    past = rows.loc[rows.day.between(0, last_day)]
    active = past.loc[past.target.gt(0), "search_id"].unique()
    return past.loc[past.search_id.isin(active)].sort_values("search_id", kind="stable")


def validation_rows(rows: pd.DataFrame, day: int) -> pd.DataFrame:
    """Прогнозируем для всех кандидатов дня, включая выдачи без действий."""
    return rows.loc[rows.day.eq(day)].sort_values("search_id", kind="stable")


def idcg10(rows: pd.DataFrame) -> pd.Series:
    """Идеальный DCG на выдачу, включая нули для поисков без действий."""
    ordered = rows[["search_id", "target"]].sort_values("target", ascending=False)
    rank = ordered.groupby("search_id", sort=False).cumcount() + 1
    gain = ordered.target.where(rank <= 10, 0) / np.log2(rank + 1)
    return gain.groupby(ordered.search_id, sort=False).sum().rename("IDCG@10")


def expected_random_ndcg(rows: pd.DataFrame) -> pd.Series:
    """Среднее по всем перестановкам без случайного перемешивания."""
    groups = rows.groupby("search_id")
    discounts = _DISCOUNTS.cumsum()[groups.size().clip(upper=10) - 1]
    expected = groups.target.mean() * discounts
    ideal = idcg10(rows)
    active = ideal.gt(0)
    return expected.loc[active] / ideal.loc[active]


def ndcg_by_search(rows: pd.DataFrame, scores) -> pd.Series:
    """Один NDCG@10 на каждую выдачу с действием, линейный выигрыш 0/1/3."""
    if isinstance(scores, pd.Series) and not scores.index.equals(rows.index):
        raise ValueError("Порядок прогнозов не совпадает с показами")
    scores = np.asarray(scores)
    if scores.shape != (len(rows),) or not np.isfinite(scores).all():
        raise ValueError("Для каждого показа нужен один конечный скор")
    candidates = rows[["search_id", "item_id", "target"]].assign(
        item_id=rows["item_id"].astype("string"), score=scores
    )
    positives = candidates.loc[candidates.target.gt(0)]
    eligible = candidates.search_id.isin(positives.search_id.unique())
    actual = candidates.loc[eligible].sort_values(
        ["search_id", "score", "item_id"], ascending=[True, False, True]
    )
    # Нулевые метки не влияют на сумму при идеальном порядке.
    ideal = positives.sort_values("target", ascending=False)

    def dcg(ordered):
        rank = ordered.groupby("search_id", sort=False).cumcount().to_numpy()
        top = rank < len(_DISCOUNTS)
        gain = ordered.loc[top, "target"] * _DISCOUNTS[rank[top]]
        return gain.groupby(ordered.loc[top, "search_id"], sort=False).sum()

    return (dcg(actual) / dcg(ideal)).rename("NDCG@10")


def evaluate(rows: pd.DataFrame, scores: dict | pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {name: ndcg_by_search(rows, values) for name, values in scores.items()}
    )


def summarize(
    daily: dict[int, pd.DataFrame], gap: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Каждая выдача имеет вес 1. Повторную проверку дня 4 показываем отдельно."""
    pooled = pd.concat(daily.values(), verify_integrity=True)
    if pooled.isna().any().any():
        raise ValueError("У правил или моделей расходятся наборы оцениваемых выдач")
    result = {f"День {day}": scores.mean() for day, scores in daily.items()}
    result["Вместе"] = pooled.mean()
    if gap is not None:
        if not gap.index.equals(daily[4].index) or not gap.columns.equals(
            daily[4].columns
        ):
            raise ValueError("Проверки дня 4 расходятся по выдачам или моделям")
        result["0-2 -> 4"] = gap.mean()
    return pd.DataFrame(result)


def paired_interval(
    diff: pd.Series, queries: pd.Series, *, seed: int = 42
) -> dict[str, float]:
    """Парный bootstrap по нормализованным запросам, с весом каждой выдачи 1."""
    if diff.empty or not diff.index.is_unique or not np.isfinite(diff).all():
        raise ValueError("Нужна конечная разность на каждую оцениваемую выдачу")
    keys = normalize_query(queries.loc[diff.index])
    keys = keys.fillna(keys.index.to_series())
    groups = diff.groupby(keys).agg(["sum", "size"])
    sums, counts = groups["sum"].to_numpy(), groups["size"].to_numpy()
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(100):
        ix = rng.integers(len(groups), size=(100, len(groups)))
        samples.extend(sums[ix].sum(axis=1) / counts[ix].sum(axis=1))
    low, high = np.quantile(samples, [0.025, 0.975])
    return {"Разница": diff.mean(), "Нижняя граница": low, "Верхняя граница": high}


def segment_masks(
    rows: pd.DataFrame, first_query_day: pd.Series, index: pd.Index
) -> dict[str, pd.Series]:
    """Срезы для основных проверок, где обучение заканчивается накануне."""
    groups = rows.groupby("search_id", sort=False)
    day = groups.day.first().loc[index]
    size = groups.size().loc[index]
    first = first_query_day.loc[index]
    history = groups.user_history_present.max().loc[index]
    viewed = groups.user_item_views_7d.max().loc[index]
    return {
        "Знакомый запрос": first.lt(day),
        "Новый запрос": first.eq(day),
        "Ровно 35 объявлений": size.eq(35),
        "Нет истории": history.eq(0),
        "Есть история, без повторного показа": history.eq(1) & viewed.eq(0),
        "Есть просмотренное объявление": viewed.gt(0),
    }


def segment_means(
    rows: pd.DataFrame, first_query_day: pd.Series, scores: pd.DataFrame
) -> pd.DataFrame:
    masks = segment_masks(rows, first_query_day, scores.index)
    return pd.DataFrame.from_dict(
        {
            label: {"Выдачи": int(mask.sum()), **scores.loc[mask].mean().to_dict()}
            for label, mask in masks.items()
        },
        orient="index",
    )


def coverage_segments(
    rows: pd.DataFrame, first_query_day: pd.Series, index: pd.Index
) -> dict[str, pd.Series]:
    """Срезы для проверки текстовых моделей из 08 и 09."""
    valid = rows.loc[rows.day.isin(VALIDATION_DAYS)]
    best = valid.groupby("search_id", sort=False).query_coverage.transform("max")
    many = (
        valid.query_coverage.eq(best).groupby(valid.search_id).sum().loc[index].gt(10)
    )
    masks = segment_masks(valid, first_query_day, index)
    return {
        "Более 10 лидеров по покрытию": many,
        "До 10 лидеров включительно": ~many,
        "Новый запрос": masks["Новый запрос"],
        "Знакомый запрос": masks["Знакомый запрос"],
        "Нет истории": masks["Нет истории"],
        "Есть просмотренное": masks["Есть просмотренное объявление"],
        "Ровно 35 объявлений": masks["Ровно 35 объявлений"],
    }
