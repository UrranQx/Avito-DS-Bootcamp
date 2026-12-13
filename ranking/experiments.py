"""Сборка признаков для YetiRank и сравнение вариантов на одинаковых выдачах."""

from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from . import CACHE, data_path
from .features import RULE, baseline_scores, load_impressions, search_queries
from .model import EXTRA_TYPES, FEATURES, fit_model, predict_scores
from .semantic import SEMANTIC
from .text import TEXT_COLUMNS, TitleCorpus
from .validation import (
    evaluate,
    paired_interval,
    summarize,
    training_rows,
    validation_rows,
)

LEXICAL_FEATURES = FEATURES + TEXT_COLUMNS
MODEL_FEATURES = LEXICAL_FEATURES + SEMANTIC
REFERENCE_MODEL = "08. RuBERT"
ANY = "Действие"
DIRECT = "Два классификатора"
CONDITIONAL = "Условный контакт"


def build_features(
    rows: pd.DataFrame, lexical: pd.DataFrame, extra: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Лексика рассчитана на выбранных строках, остальные признаки берём по индексу показа."""
    blocks = [rows[FEATURES], lexical]
    if extra is not None:
        blocks.append(extra.loc[rows.index])
    matrix = pd.concat(blocks, axis=1, verify_integrity=True)
    if not matrix.index.equals(rows.index) or not lexical.index.equals(rows.index):
        raise ValueError("Нарушен порядок показов при сборке признаков")
    return matrix


def _lexical_path(
    cache: Path, last_day: int, past: pd.DataFrame, rows: pd.DataFrame
) -> Path:
    digest = sha256(Path(__file__).with_name("text.py").read_bytes())
    digest.update(repr((pd.__version__, last_day, len(past), len(rows))).encode())
    for frame in (past, rows[["query", "title"]]):
        digest.update(
            pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes()
        )
    return cache / f"text-{digest.hexdigest()}.npy"


class Study:
    """Хранит показы train и один корпус заголовков для текущей границы обучения."""

    def __init__(self, cache: Path | None = CACHE / "validation"):
        self.cache = cache
        self.data, self.first_day = load_impressions(
            data_path("train"), extra_types=EXTRA_TYPES, keep_text=True
        )
        self.query = search_queries(self.data)
        self._corpus = None
        self._last_day = None

    def _lexical(self, last_day: int, rows: pd.DataFrame) -> pd.DataFrame:
        # В IDF входят и объявления из выдач без действий.
        past = self.data.loc[self.data.day.le(last_day), ["item_id", "title"]]
        path = None
        if self.cache is not None:
            path = _lexical_path(self.cache, last_day, past, rows)
            if path.is_file():
                values = np.load(path, allow_pickle=False)
                return pd.DataFrame(values, index=rows.index, columns=TEXT_COLUMNS)
        if self._last_day != last_day or self._corpus is None:
            # Не держим одновременно два словаря из миллионов заголовков.
            self._corpus = None
            self._corpus = TitleCorpus(past)
            self._last_day = last_day
        lexical = self._corpus.transform(rows)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                np.save(tmp, lexical.to_numpy(), allow_pickle=False)
            Path(tmp.name).replace(path)
        return lexical

    def frame(
        self,
        last_day: int,
        day: int | None = None,
        *,
        extra: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Без day берём обучение по last_day включительно, с day все показы дня проверки."""
        if day is not None and day <= last_day:
            raise ValueError("Для прогноза нужен день после обучения")
        rows = (
            training_rows(self.data, last_day)
            if day is None
            else validation_rows(self.data, day)
        )
        features = build_features(rows, self._lexical(last_day, rows), extra)
        return rows[["day", "search_id", "item_id", "target"]].join(
            features, validate="1:1"
        )

    def fit_variants(
        self, last_day: int, variants: dict[str, list[str]], *, extra=None
    ) -> dict:
        train = self.frame(last_day, extra=extra)
        return {
            name: fit_model(train, features=cols, cache_dir=self.cache)
            for name, cols in variants.items()
        }


def standardize_scores(scores, ids: pd.Series) -> pd.Series:
    """У одинаковых прогнозов внутри выдачи стандартизованный скор равен нулю."""
    values = pd.Series(np.asarray(scores), index=ids.index)
    grouped = values.groupby(ids, sort=False)
    scale = grouped.transform("std", ddof=0).replace(0, 1)
    return (values - grouped.transform("mean")) / scale


def compare_models(
    rows: pd.DataFrame, models: dict
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """NDCG по выдачам для исходного прогноза и его смеси с правилом из 01."""
    rule = standardize_scores(baseline_scores(rows)[RULE], rows.search_id)
    scores = {name: predict_scores(model, rows) for name, model in models.items()}
    blends = {
        name: 0.5 * standardize_scores(values, rows.search_id) + 0.5 * rule
        for name, values in scores.items()
    }
    return evaluate(rows, scores), evaluate(rows, blends)


def action_models(
    train: pd.DataFrame, *, cache_dir: Path | None, include_direct: bool = True
) -> dict:
    def binary(rows, target):
        examples = rows[["search_id", *MODEL_FEATURES]].assign(
            target=target.astype("int8")
        )
        return fit_model(examples, "Logloss", MODEL_FEATURES, cache_dir=cache_dir)

    positive = train.loc[train.target.gt(0)]
    models = {
        "action": binary(train, train.target.gt(0)),
        "conditional": binary(positive, positive.target.eq(3)),
    }
    if include_direct:
        models["contact"] = binary(train, train.target.eq(3))
    return models


def action_scores(models: dict, rows: pd.DataFrame) -> pd.DataFrame:
    """Контакт добавляет две единицы к весу любого действия."""
    action = predict_scores(models["action"], rows)
    conditional = predict_scores(models["conditional"], rows)
    scores = pd.DataFrame(
        {ANY: action, CONDITIONAL: action * (1 + 2 * conditional)}, index=rows.index
    )
    if "contact" in models:
        scores[DIRECT] = action + 2 * predict_scores(models["contact"], rows)
    return scores


def report(
    daily: dict, gap: pd.DataFrame, reference: str = REFERENCE_MODEL
) -> pd.DataFrame:
    table = summarize(daily, gap)
    label = "08" if reference == REFERENCE_MODEL else reference
    table[f"Разница с {label}"] = table["Вместе"] - table.loc[reference, "Вместе"]
    return table


def contrasts(
    daily: dict, pairs: dict, query: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Парные интервалы по всем выдачам и средние разности за каждый день."""
    differences = {
        day: pd.DataFrame(
            {label: scores[a] - scores[b] for label, (a, b) in pairs.items()}
        )
        for day, scores in daily.items()
    }
    pooled = pd.concat(differences.values(), verify_integrity=True)
    intervals = pd.DataFrame(
        {name: paired_interval(diff, query) for name, diff in pooled.items()}
    ).T
    by_day = pd.DataFrame({day: diff.mean() for day, diff in differences.items()}).T
    return intervals, by_day
