"""Локальные признаки сходства по RuBERT-tiny2 и USER2-small для 08 и 09."""

from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
import onnxruntime as ort
import pandas as pd
import tokenizers

REVISION = "0580fbdeab7db787152458828ac57ac7f157ab90"
URL = f"https://huggingface.co/TrendHD/rubert-tiny2-int8/resolve/{REVISION}/"
FILES = {
    "onnx/rubert-tiny2-int8.onnx": "c846bfd6d3d01599967a59a4fd36a4350ad4092f3c02232158ca67913ee71d9e",
    "tokenizer.json": "139995a730139fb2158226e69c5879159c020a71c33c87d65124914663f618ad",
}
MAX_LENGTH = 64
BATCH_SIZE = 96
BLOCK_SIZE = 4096
DIM = 312
SEMANTIC = ["rubert_cosine", "title_agreement"]

USER2_REVISION = "4a3caf0c13a10330815441c2408b7b9447f23744"
USER2_URL = (
    f"https://huggingface.co/onnx-community/USER2-small-ONNX/resolve/{USER2_REVISION}/"
)
USER2_FILES = {
    "onnx/model_int8.onnx": "b88a9860391bbd356476f188b8f04e3f1fb6a7d5fcefcdde4769ffd95c74d762",
    "tokenizer.json": "8bdc337bdee65a5fdb697df1ac7453b2ae5c34c105125eac5f68c87827395c4e",
}
USER2 = ["user2_cosine", "user2_agreement"]
USER2_PREFIXES = ("search_query: ", "search_document: ")


def prepare_model(folder: Path, url: str, files: dict[str, str]) -> None:
    """Запрашивает только отсутствующие публичные файлы зафиксированной ревизии."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for remote, expected in files.items():
        path = folder / Path(remote).name
        if not path.is_file():
            with urlopen(url + remote, timeout=120) as response:
                body = response.read()
            if sha256(body).hexdigest() != expected:
                raise ValueError(f"Ошибка SHA-256 при загрузке {remote}")
            path.write_bytes(body)
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Не совпала контрольная сумма {path}")


class Encoder:
    url, files = URL, FILES
    filename = "rubert-tiny2-int8.onnx"
    dim, batch_size = DIM, BATCH_SIZE
    prefixes = ("", "")

    def __init__(self, folder):
        folder = Path(folder)
        prepare_model(folder, self.url, self.files)
        self.tokenizer = tokenizers.Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(max_length=MAX_LENGTH)
        self.pad_id = self.tokenizer.token_to_id("[PAD]")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(
            str(folder / self.filename), opts, providers=["CPUExecutionProvider"]
        )

    def pool(self, tokens, mask):
        (state,) = self.session.run(
            ["last_hidden_state"],
            {
                "input_ids": tokens,
                "attention_mask": mask,
                "token_type_ids": np.zeros_like(tokens),
            },
        )
        return state[:, 0, :]

    def encode(self, texts, *, progress: bool = False) -> np.ndarray:
        """Нормированные векторы. Внутри блока группируем по числу токенов."""
        vectors = np.empty((len(texts), self.dim), dtype=np.float32)
        for start in range(0, len(texts), BLOCK_SIZE):
            if progress and start and start % (32 * BLOCK_SIZE) == 0:
                print(f"  Обработано {start} из {len(texts)} текстов.", flush=True)
            batch = self.tokenizer.encode_batch(
                texts[start : start + BLOCK_SIZE].tolist()
            )
            ids = [t.ids for t in batch]
            order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
            for offset in range(0, len(order), self.batch_size):
                group = order[offset : offset + self.batch_size]
                tokens = np.full(
                    (len(group), len(ids[group[-1]])), self.pad_id, dtype=np.int64
                )
                mask = np.zeros_like(tokens)
                for j, i in enumerate(group):
                    tokens[j, : len(ids[i])] = ids[i]
                    mask[j, : len(ids[i])] = 1
                pooled = self.pool(tokens, mask)
                vectors[start + np.asarray(group)] = pooled / np.linalg.norm(
                    pooled, axis=1, keepdims=True
                )
        if not np.isfinite(vectors).all():
            raise ValueError(
                f"Вектор {self.filename} содержит пропуски или бесконечность"
            )
        return vectors


class User2Encoder(Encoder):
    url, files = USER2_URL, USER2_FILES
    filename = "model_int8.onnx"
    dim, batch_size = 384, 48
    prefixes = USER2_PREFIXES

    def pool(self, tokens, mask):
        (state,) = self.session.run(
            ["last_hidden_state"],
            {
                "input_ids": tokens,
                "attention_mask": mask,
            },
        )
        # После L2-нормировки сумма и среднее по непустым позициям эквивалентны.
        return np.einsum("ijk,ij->ik", state, mask.astype(np.float32))


def similarities(
    rows: pd.DataFrame, encoder: Encoder, *, progress: bool = False
) -> np.ndarray:
    """Косинус с запросом и средний косинус с другими непустыми заголовками."""
    parts = []
    for col, prefix in zip(("query", "title"), encoder.prefixes, strict=True):
        text = rows[col].str.strip().replace("", pd.NA)
        parts.append(prefix + text if prefix else text)
    codes, unique = pd.factorize(pd.concat(parts, ignore_index=True), sort=False)
    q, t = np.split(codes, 2)
    # Код -1 для пропуска указывает на последнюю строку с нулевым вектором.
    vectors = encoder.encode(unique, progress=progress)
    vectors.resize((len(unique) + 1, encoder.dim), refcheck=False)
    groups, searches = pd.factorize(rows.search_id, sort=False)
    sums = np.zeros((len(searches), encoder.dim), dtype=np.float32)
    counts = np.bincount(groups[t >= 0], minlength=len(searches))
    result = np.full((len(rows), 2), np.nan, dtype=np.float32)
    for block in range(0, len(rows), BLOCK_SIZE):
        ix = slice(block, block + BLOCK_SIZE)
        np.add.at(sums, groups[ix], vectors[t[ix]])
    for block in range(0, len(rows), BLOCK_SIZE):
        ix = slice(block, block + BLOCK_SIZE)
        vec = vectors[t[ix]]
        result[ix, 0] = np.einsum("ij,ij->i", vectors[q[ix]], vec)
        others = sums[groups[ix]] - vec
        result[ix, 1] = np.einsum("ij,ij->i", others, vec) / np.maximum(
            counts[groups[ix]] - 1, 1
        )
    result[(q < 0) | (t < 0), 0] = np.nan
    result[(t < 0) | (counts[groups] < 2), 1] = np.nan
    return result


def _encoder_settings(model: str, folder: Path):
    if model == "rubert":
        encoder_type, columns = Encoder, SEMANTIC
        config = (
            REVISION,
            ort.__version__,
            tokenizers.__version__,
            MAX_LENGTH,
            BATCH_SIZE,
            BLOCK_SIZE,
            "v1",
        )
    elif model == "user2":
        encoder_type, columns = User2Encoder, USER2
        folder = folder / "user2-small"
        config = (
            USER2_REVISION,
            ort.__version__,
            tokenizers.__version__,
            MAX_LENGTH,
            encoder_type.batch_size,
            BLOCK_SIZE,
            encoder_type.prefixes,
            "mean-l2-v1",
        )
    else:
        raise ValueError(f"Неизвестная модель {model}")
    return encoder_type, columns, folder, config


def _cache_path(folder: Path, day: int, rows: pd.DataFrame, config: tuple) -> Path:
    digest = sha256(repr(config).encode())
    digest.update(pd.util.hash_pandas_object(rows, index=False).to_numpy().tobytes())
    return folder / f"day{day}-{digest.hexdigest()}.npy"


def semantic_features(
    data: pd.DataFrame, folder: Path, *, model: str = "rubert", progress: bool = False
) -> pd.DataFrame:
    """Сохраняем по дням только два признака на показ, без исходных текстов."""
    encoder_type, columns, folder, config = _encoder_settings(model, Path(folder))
    folder.mkdir(parents=True, exist_ok=True)
    encoder = None
    result = pd.DataFrame(np.nan, index=data.index, columns=columns, dtype="float32")
    for day, rows in data[["day", "search_id", "query", "title"]].groupby(
        "day", sort=True
    ):
        path = _cache_path(folder, day, rows, config)
        if not path.exists():
            if encoder is None:
                encoder = encoder_type(folder)
            values = similarities(rows, encoder, progress=progress)
            with NamedTemporaryFile(dir=folder, delete=False) as tmp:
                np.save(tmp, values, allow_pickle=False)
            Path(tmp.name).replace(path)
        values = np.load(path, allow_pickle=False)
        if values.shape != (len(rows), 2) or np.any(np.abs(values) > 1.0001):
            raise ValueError(f"Некорректный кэш {path}")
        result.loc[rows.index] = values
        if progress:
            print(f"В день {day} обработано {len(rows)} показов.", flush=True)
    return result
