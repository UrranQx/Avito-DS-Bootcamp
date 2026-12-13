"""Чтение показов, покрытие запроса и правила из 01."""

from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .text import tokenize

RULE = "Текст + просмотр + цена"


@lru_cache(maxsize=100_000)
def _query_words(query: str) -> frozenset[str]:
    return frozenset(tokenize(query))


def query_coverage(query: str, title: str) -> float:
    words = _query_words(query)
    if not words or not title:
        return 0.0
    return len(words.intersection(tokenize(title))) / len(words)


def baseline_scores(rows: pd.DataFrame) -> dict[str, pd.Series]:
    pctr = rows["pctr"]
    text = np.log(pctr.clip(lower=1e-8)) + 0.5 * rows["query_coverage"]
    view = 1.5 * rows["user_item_views_7d"].gt(0)
    price = 0.5 * np.exp(-rows["price_vs_user_logcat_median_7d"].abs()).fillna(0.0)
    return {
        "pctr": pctr,
        "Текст": text,
        "Текст + просмотр": text + view,
        "Текст + цена": text + price,
        RULE: text + view + price,
    }


def normalize_query(queries: pd.Series) -> pd.Series:
    return queries.str.lower().str.split().str.join(" ").replace("", pd.NA)


def search_queries(rows: pd.DataFrame) -> pd.Series:
    """Берём первый непустой текст в каждой выдаче."""
    query = rows["query"].str.strip().replace("", pd.NA)
    return query.groupby(rows.search_id, sort=False).first()


def _first_query_day(parts: list[pd.DataFrame]) -> pd.Series:
    # Знакомство с запросом учитывает и выдачи без действий.
    searches = pd.concat(parts, ignore_index=True)
    searches["query"] = normalize_query(searches["query"])
    by_id = searches.groupby("search_id", sort=False)
    if by_id.day.nunique().gt(1).any() or by_id["query"].nunique().gt(1).any():
        raise ValueError("Разные дни или запросы внутри выдачи")
    searches = by_id.first()
    return searches.groupby("query", sort=False).day.transform("min")


def load_impressions(
    path: Path,
    *,
    score_days: Iterable[int] | None = None,
    extra_types: dict[str, str] | None = None,
    keep_text: bool = False,
    labeled: bool = True,
) -> tuple[pd.DataFrame, pd.Series]:
    """Отбор дней ограничивает показы, но не поиск первого дня запроса."""
    types = {
        "search_id": "string",
        "item_id": "string",
        "day": "int8",
        "target": "int8",
        "query": "string",
        "title": "string",
        "pctr": "float64",
        "user_history_present": "float64",
        "user_item_views_7d": "float64",
        "price_vs_user_logcat_median_7d": "float64",
        **(extra_types or {}),
    }
    if not labeled:
        del types["target"]
    parts, queries = [], []
    with pd.read_csv(
        path,
        usecols=list(types),
        dtype=types,
        keep_default_na=False,
        na_values={k: [""] for k, v in types.items() if v == "float64"},
        chunksize=250_000,
    ) as reader:
        for chunk in reader:
            queries.append(chunk[["search_id", "day", "query"]].drop_duplicates())
            rows = (
                chunk
                if score_days is None
                else chunk.loc[chunk.day.isin(score_days)].copy()
            )
            rows["query_coverage"] = np.fromiter(
                (
                    query_coverage(q, t)
                    for q, t in zip(rows["query"], rows["title"], strict=True)
                ),
                dtype=np.float64,
                count=len(rows),
            )
            parts.append(rows if keep_text else rows.drop(columns=["query", "title"]))
    _query_words.cache_clear()

    return pd.concat(parts, ignore_index=True), _first_query_day(queries)
