"""Ранжирование объявлений внутри поисковой выдачи."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "catboost_info"


def data_path(name: str) -> Path:
    """Ноутбуки могут читать распакованные CSV или исходные файлы в корне."""
    unpacked = ROOT / "data" / f"{name}.csv"
    if unpacked.is_file():
        return unpacked
    return ROOT / (f"{name}.csv" if name == "sample_submission" else f"{name}.csv.gz")
