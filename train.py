import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from pack_submission import align_predictions
from ranking.features import DATA_DIR, FEATURE_SETS, KEY_COLUMNS, build_features, load_data
from ranking.model import DEFAULT_ITERATIONS, OBJECTIVES, fit_model


def main():
    parser = argparse.ArgumentParser(description="Train the ranker and write a submission CSV.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path, default=Path("submission.csv"))
    parser.add_argument("--objective", choices=OBJECTIVES, default="ranker")
    parser.add_argument("--features", choices=FEATURE_SETS, default="personalized")
    parser.add_argument("--iterations", type=int, default=DEFAULT_ITERATIONS)
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations must be positive")

    columns = FEATURE_SETS[args.features]
    train = load_data(args.data_dir / "train.csv")
    model = fit_model(
        train, build_features(train)[columns], args.objective, iterations=args.iterations
    )
    del train

    test = load_data(args.data_dir / "test.csv")
    scores = model.predict(build_features(test)[columns])
    predictions = test[KEY_COLUMNS].assign(score=scores)
    sample_keys = pd.read_csv(
        args.data_dir / "sample_submission.csv", usecols=KEY_COLUMNS,
        dtype="string", keep_default_na=False,
    )
    submission = align_predictions(sample_keys, predictions)

    with NamedTemporaryFile(dir=args.output.parent, suffix=".tmp", delete=False) as staged:
        staged_path = Path(staged.name)
    try:
        submission.to_csv(staged_path, index=False)
        staged_path.replace(args.output)
    finally:
        staged_path.unlink(missing_ok=True)
    print(f"{args.output} ({len(submission):,} predictions)")


if __name__ == "__main__":
    main()
