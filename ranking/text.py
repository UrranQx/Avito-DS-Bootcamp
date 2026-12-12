"""Лексические признаки запроса и заголовка для 06_text_relevance."""

import math
import re
from collections import Counter
from functools import lru_cache

import numpy as np
import pandas as pd


_TOKEN = re.compile(r"[^\W_]+")
_NUMBER = re.compile(r"\d+")
_MODEL = re.compile(r"\b([a-zа-я]{1,12})[ -]?(\d+[a-zа-я]*)\b")
_ALIASES = {
    "apple": "apple эппл iphone айфон macbook макбук ipad айпад",
    "samsung": "samsung самсунг",
    "sony": "sony сони playstation ps4 ps5",
    "microsoft": "microsoft xbox иксбокс",
    "nike": "nike найк",
    "zara": "zara зара",
    "bmw": "bmw бмв",
    "canon": "canon кэнон кенон",
    "ваз": "ваз vaz",
}
_BRAND = {word: brand for brand, words in _ALIASES.items() for word in words.split()}
TEXT_COLUMNS = [
    "tfidf_cosine", "bm25", "trigram_dice", "number_coverage", "brand_match", "model_coverage",
]


def _words(text):
    return _TOKEN.findall(text.lower().replace("ё", "е"))


def _trigrams(text):
    padded = f" {text} "
    return {padded[i:i + 3] for i in range(len(padded) - 2)}


def _details(words):
    text = " ".join(words)
    return (
        _trigrams(text),
        set(_NUMBER.findall(text)),
        {_BRAND[w] for w in words if w in _BRAND},
        {("ps" if prefix == "playstation" else "iphone" if prefix == "айфон" else prefix, number)
         for prefix, number in _MODEL.findall(text)},
    )


def _fraction(query, title):
    return len(query & title) / len(query) if query else np.nan


class TitleCorpus:
    """Частоты по непустым заголовкам обучающего периода. Один документ на item_id."""

    def __init__(self, past):
        titles = past.loc[past.title.str.strip().ne(""), ["item_id", "title"]]
        titles = titles.drop_duplicates("item_id")
        df = Counter()
        length = 0
        self.n = 0
        for title in titles.title:
            words = _words(title)
            if words:
                self.n += 1
                length += len(words)
                df.update(set(words))
        if not self.n:
            raise ValueError("Нет непустых заголовков для расчёта IDF")
        self.avg_length = length / self.n
        self.idf = {w: math.log((self.n + 1) / (count + 1)) + 1 for w, count in df.items()}
        self.unknown = math.log(self.n + 1) + 1
        self.bm_idf = {w: math.log((self.n + 1) / (count + .5)) for w, count in df.items()}

    def transform(self, rows):
        def weight(w):
            return self.idf.get(w, self.unknown)

        @lru_cache(maxsize=4096)
        def query_info(text):
            words = _words(text)
            terms = set(words)
            return terms, sum(weight(w) ** 2 for w in terms), _details(words)

        result = np.empty((len(rows), len(TEXT_COLUMNS)), dtype=np.float32)
        for i, (query, title) in enumerate(zip(rows["query"], rows.title)):
            q, q_norm2, (q_chars, q_nums, q_brands, q_models) = query_info(query)
            words = _words(title)
            counts = Counter(words)
            overlap = q.intersection(counts)
            # Бинарный TF для косинуса, полная частота слова для BM25.
            denom = math.sqrt(q_norm2 * sum(weight(w) ** 2 for w in counts))
            cosine = sum(weight(w) ** 2 for w in overlap) / denom if denom else 0
            k = 1.2 * (.25 + .75 * len(words) / self.avg_length)
            bm25 = sum(self.bm_idf.get(w, math.log(2 * (self.n + 1))) * 2.2 * counts[w]
                       / (counts[w] + k) for w in overlap)
            chars, nums, brands, models = _details(words)
            dice = 2 * len(q_chars & chars) / max(1, len(q_chars) + len(chars))
            result[i] = (cosine, bm25, dice, _fraction(q_nums, nums),
                         _fraction(q_brands, brands), _fraction(q_models, models))
        return pd.DataFrame(result, index=rows.index, columns=TEXT_COLUMNS)
