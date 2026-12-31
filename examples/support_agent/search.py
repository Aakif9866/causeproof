"""Hybrid policy search: keyword (FTS5 bm25) and embedding rankings joined by reciprocal rank fusion."""

import functools
import re
import sqlite3
from pathlib import Path

import numpy as np

DOCS = {p.stem: p.read_text() for p in sorted((Path(__file__).parent / "policies").glob("*.md"))}


@functools.cache
def _model():
    from fastembed import TextEmbedding

    return TextEmbedding("BAAI/bge-small-en-v1.5")


def embed(texts: list[str]) -> np.ndarray:
    return np.array(list(_model().embed(texts)))


@functools.cache
def _doc_vectors(embed_fn) -> np.ndarray:
    return embed_fn(list(DOCS.values()))


def _keyword(query: str) -> list[str]:
    words = re.findall(r"\w+", query.lower())
    if not words:
        return []
    db = sqlite3.connect(":memory:")
    db.execute("CREATE VIRTUAL TABLE d USING fts5(name UNINDEXED, body, tokenize='porter')")
    db.executemany("INSERT INTO d VALUES(?,?)", DOCS.items())
    match = " OR ".join(f'"{w}"' for w in words)
    return [n for (n,) in db.execute("SELECT name FROM d WHERE d MATCH ? ORDER BY bm25(d)", (match,))]


def search(query: str, k: int = 2, embed_fn=embed) -> list[str]:
    # bge vectors are normalised, so a dot product is cosine similarity.
    order = np.argsort(-(_doc_vectors(embed_fn) @ embed_fn([query])[0]))
    names = list(DOCS)
    score = dict.fromkeys(names, 0.0)
    for ranking in (_keyword(query), [names[i] for i in order]):
        for rank, name in enumerate(ranking):
            score[name] += 1 / (60 + rank)
    return [DOCS[n] for n in sorted(names, key=lambda n: -score[n])[:k]]
