"""Обучить вариант из 08 на всех днях train и подготовить полный CSV для упаковки."""

import argparse
from pathlib import Path

import pandas as pd

from pack_submission import CANDIDATE_KEY, align_predictions
from ranking.features import load_impressions
from ranking.model import EXTRA_TYPES, FEATURES, fit_model, predict_scores
from ranking.semantic import SEMANTIC, semantic_features
from ranking.text import TEXT_COLUMNS, TitleCorpus
from ranking.validation import training_rows


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "catboost_info"
MODEL_FEATURES = FEATURES + TEXT_COLUMNS + SEMANTIC


def design(rows, corpus, semantic):
    features = pd.concat(
        [rows[FEATURES], corpus.transform(rows), semantic.loc[rows.index]], axis=1
    )
    if not features.index.equals(rows.index) or list(features) != MODEL_FEATURES:
        raise ValueError("Нарушен порядок показов или признаков модели 08")
    return features


def train():
    rows, _ = load_impressions(
        ROOT / "train.csv.gz", extra_types=EXTRA_TYPES, keep_text=True
    )
    if set(rows.day.unique()) != set(range(5)):
        raise ValueError("Ожидаются дни train с 0 по 4")
    # IDF и сходство внутри выдачи считаем до отбора групп с действием, как в 08.
    corpus = TitleCorpus(rows[["item_id", "title"]])
    semantic = semantic_features(rows, CACHE / "semantic")
    active = training_rows(rows, last_day=4)
    del rows
    print(f"Обучение на днях 0–4 — {active.search_id.nunique()} выдач, {len(active)} показов.")
    fit = pd.concat(
        [active[["search_id", "target"]], design(active, corpus, semantic)], axis=1
    )
    del active, semantic
    model = fit_model(fit, features=MODEL_FEATURES, cache_dir=CACHE / "final" / "08_rubert")
    return model, corpus


def predict(model, corpus):
    test, _ = load_impressions(
        ROOT / "test.csv.gz", extra_types=EXTRA_TYPES, keep_text=True, labeled=False
    )
    if test.day.min() <= 4:
        raise ValueError("Дни test должны быть позже train")
    semantic = semantic_features(test, CACHE / "semantic", progress=True)
    predictions = test[CANDIDATE_KEY].copy()
    predictions["score"] = predict_scores(model, design(test, corpus, semantic))
    template = pd.read_csv(
        ROOT / "sample_submission.csv", usecols=CANDIDATE_KEY, dtype="string",
        keep_default_na=False,
    )
    return align_predictions(template, predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "submission.csv")
    output = parser.parse_args().output
    if output.exists():
        parser.error(f"{output} уже существует. Выберите другое имя через --output.")
    model, corpus = train()
    submission = predict(model, corpus)
    submission.to_csv(output, index=False, mode="x")
    print(f"{output} — {len(submission)} пар, {submission.search_id.nunique()} выдач.")


if __name__ == "__main__":
    main()
