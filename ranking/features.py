import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
KEY_COLUMNS = ["search_id", "item_id"]
CATEGORICAL_COLUMNS = ["category", "location_id"]
HISTORY_FLAGS = ["user_known", "user_history_present"]
HISTORY_VALUES = [
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_item_hours_since_view",
    "user_logcat_view_share_7d",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]
ITEM_NUMERIC_COLUMNS = ["pctr", "price", "item_age_days"]
RAW_NUMERIC_COLUMNS = ITEM_NUMERIC_COLUMNS + HISTORY_FLAGS + HISTORY_VALUES
TABULAR_COLUMNS = ITEM_NUMERIC_COLUMNS + CATEGORICAL_COLUMNS + [
    "pctr_percentile",
    "pctr_gap_to_best",
    "log_price_vs_search_median",
]
TEXT_COLUMNS = ["query_coverage", "rare_term_coverage"]
HISTORY_COLUMNS = HISTORY_FLAGS + HISTORY_VALUES + ["user_price_similarity"]
FEATURE_SETS = {
    "tabular": TABULAR_COLUMNS,
    "text": TABULAR_COLUMNS + TEXT_COLUMNS,
    "history_flags": TABULAR_COLUMNS + TEXT_COLUMNS + HISTORY_FLAGS,
    "personalized": TABULAR_COLUMNS + TEXT_COLUMNS + HISTORY_COLUMNS,
}

TOKEN_PATTERN = re.compile(r"[^\W_]+")


def load_data(path):
    strings = KEY_COLUMNS + CATEGORICAL_COLUMNS + ["query", "title"]
    return pd.read_csv(
        path,
        dtype={
            **dict.fromkeys(strings, "string"),
            **dict.fromkeys(RAW_NUMERIC_COLUMNS, "float32"),
            "day": "int16",
            "target": "int8",
        },
        keep_default_na=False,
        na_values={column: [""] for column in RAW_NUMERIC_COLUMNS},
    )


def _tokens(text):
    text = text.lower().replace("ё", "е").replace("[скрыто]", " ")
    return set(TOKEN_PATTERN.findall(text))


def text_features(rows):
    query = rows["query"].fillna("").to_numpy()
    title = rows["title"].fillna("").to_numpy()
    coverage = np.zeros(len(rows), dtype=np.float32)
    weighted_coverage = np.zeros(len(rows), dtype=np.float32)

    for positions in rows.groupby("search_id", sort=False).indices.values():
        terms = _tokens(query[positions[0]])
        if not terms:
            continue
        matches = [sorted(terms & _tokens(title[position])) for position in positions]
        counts = Counter(term for match in matches for term in match)
        weights = {
            term: 1 + np.log((len(positions) + 1) / (counts[term] + 1))
            for term in sorted(terms)
        }
        total_weight = sum(weights.values())
        coverage[positions] = [len(match) / len(terms) for match in matches]
        weighted_coverage[positions] = [
            sum(weights[term] for term in match) / total_weight for match in matches
        ]

    return pd.DataFrame(
        dict(zip(TEXT_COLUMNS, (coverage, weighted_coverage))), index=rows.index
    )


def build_features(rows):
    features = rows[RAW_NUMERIC_COLUMNS + CATEGORICAL_COLUMNS].copy()
    for column in CATEGORICAL_COLUMNS:
        features[column] = features[column].fillna("").replace("", "__MISSING__").astype(object)

    search = rows["search_id"]
    pctr = features["pctr"].groupby(search, sort=False)
    features["pctr_percentile"] = pctr.rank(pct=True).astype("float32")
    features["pctr_gap_to_best"] = pctr.transform("max") - features["pctr"]
    log_price = np.log1p(features["price"].clip(lower=0))
    features["log_price_vs_search_median"] = (
        log_price - log_price.groupby(search, sort=False).transform("median")
    )
    features["user_price_similarity"] = np.exp(
        -features["price_vs_user_logcat_median_7d"].abs()
    )
    return features.join(text_features(rows))


def baseline_scores(features):
    log_pctr = np.log(features["pctr"].fillna(0).clip(lower=1e-8))
    text_score = log_pctr + 0.5 * features["query_coverage"]
    return {
        "pctr": features["pctr"].fillna(0),
        "pctr + word coverage": text_score,
        "pctr + rare word coverage": log_pctr + 0.5 * features["rare_term_coverage"],
        "pctr + text + prior item view": text_score + 1.5 * features["user_item_views_7d"].gt(0),
        "pctr + text + user price": text_score + 0.5 * features["user_price_similarity"].fillna(0),
    }
