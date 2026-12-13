"""Статистика предыдущих показов. Границы считаются по целым дням."""

import numpy as np
import pandas as pd

from .features import normalize_query, search_queries

KEY_COLUMNS = ["day", "item_id", "query_key", "category", "price_band"]
_GROUP_STATS = ["mature", "action_rate", "contact_rate", "actual_expected"]
_ITEM_STATS = ["shows", "mature", "opens", "contacts", "action_rate", "actual_expected"]
GROUP_FEATURES = [f"{key}_{stat}" for key in ("cat", "band") for stat in _GROUP_STATS]
ITEM_FEATURES = [f"{key}_{stat}" for key in ("item", "pair") for stat in _ITEM_STATS]


HISTORY_COLUMNS = GROUP_FEATURES + ITEM_FEATURES


def history_keys(rows: pd.DataFrame) -> pd.DataFrame:
    """Ключи показа без меток. Восстанавливаем пропуски запроса только внутри выдачи."""
    keys = rows[["day", "item_id", "category"]].copy()
    keys["query_key"] = rows.search_id.map(normalize_query(search_queries(rows)))
    price = rows.price
    keys["price_band"] = np.floor(np.log2(price.where(price > 0))).mask(
        price.eq(0), -np.inf
    )
    return keys


def historical_features(
    source: pd.DataFrame, current: pd.DataFrame, *, through: int, smoothing: int = 20
) -> pd.DataFrame:
    """Строит признаки к началу периода current, источник ограничен днём through.

    source содержит history_keys, pctr и target для всех показов train.
    Для нескольких дней current используем единый срез на начало первого дня.
    """
    if smoothing <= 0 or current.empty:
        raise ValueError("Нужны положительное сглаживание и непустой период")
    start = int(current.day.min())
    shown_end = min(through, start - 1)
    labeled_end = min(through, start - 2)
    shown = source.loc[source.day <= shown_end, KEY_COLUMNS].copy()
    ready = source.loc[source.day <= labeled_end, ["target", "pctr"]]
    if not ready.target.isin([0, 1, 3]).all() or not ready.pctr.between(0, 1).all():
        raise ValueError("Некорректная метка или pctr в прошлом")
    shown["shows"] = 1
    shown["mature"] = shown.day.le(labeled_end).astype("int32")
    # Выравнивание по индексу оставляет у вчерашних показов только счётчик shows.
    shown["opens"] = ready.target.eq(1).astype("int32")
    shown["contacts"] = ready.target.eq(3).astype("int32")
    shown["p"] = ready.pctr
    prior = ready.target.gt(0).mean()
    mean_pctr = ready.pctr.mean()
    scale = prior / mean_pctr if mean_pctr > 0 else np.nan
    contact_prior = ready.target.eq(3).mean()

    def aggregate(past, keys, prefix, fields):
        counts = ["shows", "mature", "opens", "contacts", "p"]
        g = past.groupby(keys, sort=False, dropna=True)[counts].sum()
        n = g.mature.where(g.mature > 0)
        numerator = g.opens + g.contacts + smoothing * prior
        g["action_rate"] = numerator / (n + smoothing)
        g["contact_rate"] = (g.contacts + smoothing * contact_prior) / (n + smoothing)
        expected = g.p * scale + smoothing * prior
        g["actual_expected"] = (numerator / expected.where(expected > 0)).where(
            n.notna()
        )
        out = current[keys].join(g[fields], on=keys, how="left", validate="m:1")[fields]
        for field in set(fields) & set(counts):
            out[field] = out[field].fillna(0)
        return out.astype("float32").add_prefix(prefix + "_")

    category = aggregate(shown, ["category"], "cat", _GROUP_STATS)
    band = aggregate(shown, ["category", "price_band"], "band", _GROUP_STATS)
    # После расчёта глобальных и категорийных статистик нужны только совпадающие ID.
    matches = shown.loc[shown.item_id.isin(current.item_id.unique())]
    item = aggregate(matches, ["item_id"], "item", _ITEM_STATS)
    pair = aggregate(matches, ["query_key", "item_id"], "pair", _ITEM_STATS)
    return pd.concat([category, band, item, pair], axis=1)


def build_history(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """История к началу каждого дня train и отдельный срез для дня 4 без дня 3."""
    source = history_keys(data).join(data[["target", "pctr"]])
    history = pd.DataFrame(index=data.index, columns=HISTORY_COLUMNS, dtype="float32")
    for day, group in source.groupby("day", sort=True):
        values = historical_features(source, group[KEY_COLUMNS], through=int(day) - 1)
        if not values.index.equals(group.index) or list(values) != HISTORY_COLUMNS:
            raise ValueError("Нарушен порядок показов или исторических признаков")
        history.loc[group.index] = values
    gap = historical_features(
        source, source.loc[source.day.eq(4), KEY_COLUMNS], through=2
    )
    return history, gap
