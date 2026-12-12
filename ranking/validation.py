"""Временные проверки и метрика из task1. Единица оценки — search_id."""

import numpy as np
import pandas as pd


VALIDATION_DAYS = (3, 4)


def training_rows(rows, last_day):
    """Для парного ранжирования оставляем целиком выдачи с действием."""
    past = rows.loc[rows.day.between(0, last_day)]
    active = past.loc[past.target.gt(0), "search_id"].unique()
    return past.loc[past.search_id.isin(active)].sort_values("search_id", kind="stable")


def validation_rows(rows, day):
    """Прогнозируем для всех кандидатов дня, включая выдачи без действий."""
    return rows.loc[rows.day.eq(day)].sort_values("search_id", kind="stable")


def ndcg_by_search(rows, scores):
    """Один NDCG@10 на каждую выдачу с действием, линейный выигрыш 0/1/3."""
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
    discounts = 1.0 / np.log2(np.arange(2, 12))

    def dcg(ordered):
        rank = ordered.groupby("search_id", sort=False).cumcount().to_numpy()
        top = rank < len(discounts)
        gain = ordered.loc[top, "target"] * discounts[rank[top]]
        return gain.groupby(ordered.loc[top, "search_id"], sort=False).sum()

    return (dcg(actual) / dcg(ideal)).rename("NDCG@10")


def summarize(daily):
    """По дням и по объединению выдач. Проверку с зазором передаём отдельно."""
    pooled = pd.concat(daily.values(), verify_integrity=True)
    if pooled.isna().any().any():
        raise ValueError("У правил или моделей расходятся наборы оцениваемых выдач")
    result = {f"День {day}": scores.mean() for day, scores in daily.items()}
    result["Вместе"] = pooled.mean()
    return pd.DataFrame(result)


def paired_interval(diff, queries, *, seed=42):
    """Парный bootstrap по нормализованным запросам, с весом каждой выдачи 1."""
    if diff.empty or not diff.index.is_unique or not np.isfinite(diff).all():
        raise ValueError("Нужна конечная разность на каждую оцениваемую выдачу")
    keys = queries.loc[diff.index].str.lower().str.split().str.join(" ").replace("", pd.NA)
    keys = keys.fillna(keys.index.to_series())
    groups = diff.groupby(keys).agg(["sum", "size"])
    sums, counts = groups["sum"].to_numpy(), groups["size"].to_numpy()
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(100):
        ix = rng.integers(len(groups), size=(100, len(groups)))
        samples.extend(sums[ix].sum(axis=1) / counts[ix].sum(axis=1))
    low, high = np.quantile(samples, [.025, .975])
    return {"Δ": diff.mean(), "Нижняя граница": low, "Верхняя граница": high}


def segment_means(rows, first_query_day, scores):
    """Средние по срезам одного дня при обучении на всех предыдущих днях."""
    day, = rows.day.unique()
    groups = rows.groupby("search_id", sort=False)
    size = groups.size().loc[scores.index]
    first = first_query_day.loc[scores.index]
    history = groups.user_history_present.max().loc[scores.index]
    viewed = groups.user_item_views_7d.max().loc[scores.index]
    masks = {
        "Знакомый запрос": first.lt(day),
        "Новый запрос": first.eq(day),
        "Ровно 35 объявлений": size.eq(35),
        "Нет истории": history.eq(0),
        "Есть история, без повторного показа": history.eq(1) & viewed.eq(0),
        "Есть просмотренное объявление": viewed.gt(0),
    }
    return pd.DataFrame.from_dict({
        label: {"Выдачи": int(mask.sum()), **scores.loc[mask].mean().to_dict()}
        for label, mask in masks.items()
    }, orient="index")
