"""Текстовые признаки и простые правила из 01_baselines."""

import re
from functools import lru_cache

import numpy as np
import pandas as pd


_WORD = re.compile(r"[^\W_]+")


@lru_cache(maxsize=100_000)
def _query_words(query):
    return frozenset(_WORD.findall(query.lower().replace("ё", "е")))


def query_coverage(query, title):
    words = _query_words(query)
    if not words or not title:
        return 0.0
    title_words = _WORD.findall(title.lower().replace("ё", "е"))
    return len(words.intersection(title_words)) / len(words)


def baseline_scores(rows):
    """Скоры по всем кандидатам в исходном порядке, без обращения к target."""
    pctr = rows["pctr"]
    text = np.log(pctr.clip(lower=1e-8)) + 0.5 * rows["query_coverage"]
    view = 1.5 * rows["user_item_views_7d"].gt(0)
    price = 0.5 * np.exp(-rows["price_vs_user_logcat_median_7d"].abs()).fillna(0.0)
    return {
        "pctr": pctr,
        "Текст": text,
        "Текст + просмотр": text + view,
        "Текст + цена": text + price,
        "Текст + просмотр + цена": text + view + price,
    }


def load_impressions(path, *, score_days=None, extra_types=None, keep_text=False, labeled=True):
    """Возвращает показы и первый день запроса. Без score_days берёт все дни файла."""
    types = {
        "search_id": "string", "item_id": "string", "day": "int8", "target": "int8",
        "query": "string", "title": "string", "pctr": "float64",
        "user_history_present": "float64", "user_item_views_7d": "float64",
        "price_vs_user_logcat_median_7d": "float64",
        **(extra_types or {}),
    }
    if not labeled:
        del types["target"]
    parts, queries = [], []
    with pd.read_csv(
        path, usecols=list(types), dtype=types, keep_default_na=False,
        na_values={k: [""] for k, v in types.items() if v == "float64"},
        chunksize=250_000,
    ) as reader:
        for chunk in reader:
            queries.append(chunk[["search_id", "day", "query"]].drop_duplicates())
            rows = chunk if score_days is None else chunk.loc[chunk.day.isin(score_days)].copy()
            rows["query_coverage"] = np.fromiter(
                (query_coverage(q, t) for q, t in zip(rows["query"], rows["title"])),
                dtype=np.float64, count=len(rows),
            )
            parts.append(rows if keep_text else rows.drop(columns=["query", "title"]))
    _query_words.cache_clear()

    # Для среза «знакомый запрос» учитываем и выдачи без действий, как в EDA.
    searches = pd.concat(queries, ignore_index=True)
    searches["query"] = searches["query"].str.lower().str.split().str.join(" ").replace("", pd.NA)
    by_id = searches.groupby("search_id", sort=False)
    if by_id.day.nunique().gt(1).any() or by_id["query"].nunique().gt(1).any():
        raise ValueError("Разные дни или запросы внутри выдачи")
    searches = by_id.first()
    first_day = searches.groupby("query", sort=False).day.transform("min")
    return pd.concat(parts, ignore_index=True), first_day
