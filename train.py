"""Обучить YetiRank из 08 на днях 0-4 и записать прогнозы для всех пар test."""

import argparse
from pathlib import Path

import pandas as pd
from catboost import CatBoostRanker

from pack_submission import CANDIDATE_KEY, align_predictions
from ranking import CACHE, ROOT
from ranking.experiments import MODEL_FEATURES, build_features
from ranking.features import load_impressions
from ranking.model import EXTRA_TYPES, fit_model, predict_scores
from ranking.semantic import semantic_features
from ranking.text import TitleCorpus
from ranking.validation import training_rows


def model_features(
    rows: pd.DataFrame, corpus: TitleCorpus, semantic: pd.DataFrame
) -> pd.DataFrame:
    features = build_features(rows, corpus.transform(rows), semantic)
    if list(features) != MODEL_FEATURES:
        raise ValueError("Нарушен порядок признаков модели 08")
    return features


def train() -> tuple[CatBoostRanker, TitleCorpus]:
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
    print(
        f"Обучаем на {active.search_id.nunique()} выдачах за дни 0-4 ({len(active)} показов)."
    )
    examples = pd.concat(
        [active[["search_id", "target"]], model_features(active, corpus, semantic)],
        axis=1,
    )
    del active, semantic
    model = fit_model(
        examples, features=MODEL_FEATURES, cache_dir=CACHE / "final" / "08_rubert"
    )
    return model, corpus


def predict(model: CatBoostRanker, corpus: TitleCorpus) -> pd.DataFrame:
    test, _ = load_impressions(
        ROOT / "test.csv.gz", extra_types=EXTRA_TYPES, keep_text=True, labeled=False
    )
    if test.day.min() <= 4:
        raise ValueError("Дни test должны быть позже train")
    semantic = semantic_features(test, CACHE / "semantic", progress=True)
    predictions = test[CANDIDATE_KEY].copy()
    predictions["score"] = predict_scores(model, model_features(test, corpus, semantic))
    template = pd.read_csv(
        ROOT / "sample_submission.csv",
        usecols=CANDIDATE_KEY,
        dtype="string",
        keep_default_na=False,
    )
    return align_predictions(template, predictions)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "submission.csv")
    output = parser.parse_args().output
    if output.exists():
        parser.error(f"{output} уже существует. Выберите другое имя через --output.")
    model, corpus = train()
    submission = predict(model, corpus)
    submission.to_csv(output, index=False, mode="x")
    print(
        f"В {output} записано {len(submission)} пар из {submission.search_id.nunique()} выдач."
    )


if __name__ == "__main__":
    main()
