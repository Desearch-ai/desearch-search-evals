"""Pinned benchmark sources, downloaded on first use and checked by SHA-256; nothing is redistributed here."""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import os
import tempfile
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

import httpx

from agents.settings import CACHE, SETS


@dataclass(frozen=True)
class Source:
    url: str
    sha256: str
    filename: str
    rows: int


BROWSECOMP = Source(
    "https://openaipublic.blob.core.windows.net/simple-evals/browse_comp_test_set.csv",
    "7b24471cd5b3eb2a46830a14802b5c029ea62f488ff75a0f88af7923d1454abf",
    "browse_comp_test_set.csv",
    1266,
)
DSQA = Source(
    "https://huggingface.co/datasets/google/deepsearchqa/resolve/b2623f8653065c2672de6d941fc5434cd652376c/DSQA-full.csv",
    "25d48dcf7efa872e5467032e8b8eedf38d301f59a252d0da95cda584baa78396",
    "DSQA-full.csv",
    900,
)
AAO = Source(
    "https://huggingface.co/datasets/ArtificialAnalysis/AA-Omniscience-Public/resolve/e4883edbb9f5ccf2b2a8fdc6fb65e01a58e99849/AA-Omniscience_dataset_public.csv",
    "1e04603dafa3bd0d16d8151f07a5eb74c43d90c3a85d2fca120da2359174d02f",
    "AA-Omniscience_dataset_public.csv",
    600,
)


FRAMES = Source(
    "https://huggingface.co/datasets/google/frames-benchmark/resolve/58d9fb6330f3ab1316d1eca12e5e8ef23dcc22ef/test.tsv",
    "4255093c93b595b5b04c7c8dde290b48ec87d72ca0fb0b760d9dd02740d669ff",
    "frames-test.tsv",
    824,
)


class SourceError(RuntimeError):
    """An upstream source could not be fetched or verified."""


@dataclass
class Task:
    id: str
    question: str
    answer: str
    metadata: dict[str, Any] = field(default_factory=dict)


def fetch(src: Source) -> bytes:
    """Return the source bytes, downloading once and verifying the pinned hash."""
    path = CACHE / src.filename
    if path.exists():
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() == src.sha256:
            return data
    data = download(src.url)
    actual = hashlib.sha256(data).hexdigest()
    if actual != src.sha256:
        raise SourceError(
            f"SHA-256 mismatch for {src.url}: expected {src.sha256}, got {actual}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        handle.write(data)
    Path(handle.name).replace(path)
    return data


def download(url: str) -> bytes:
    headers = {}
    if "huggingface.co" in url and os.environ.get("HF_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['HF_TOKEN']}"
    try:
        response = httpx.get(url, headers=headers, follow_redirects=True, timeout=120.0)
        response.raise_for_status()
    except httpx.HTTPError as error:
        raise SourceError(f"failed to download {url}: {error}") from error
    return response.content


def rows(src: Source, delimiter: str = ",") -> list[dict[str, str]]:
    csv.field_size_limit(2**31 - 1)
    text = fetch(src).decode("utf-8-sig")
    found = list(csv.DictReader(io.StringIO(text, newline=""), delimiter=delimiter))
    if len(found) != src.rows:
        raise SourceError(f"{src.filename}: expected {src.rows} rows, got {len(found)}")
    return found


def derive_key(password: str, length: int) -> bytes:
    """Repeat SHA-256(password) to length bytes, as simple-evals does."""
    digest = hashlib.sha256(password.encode()).digest()
    return digest * (length // len(digest)) + digest[: length % len(digest)]


def decrypt(ciphertext_b64: str, password: str) -> str:
    encrypted = base64.b64decode(ciphertext_b64)
    key = derive_key(password, len(encrypted))
    return bytes(a ^ b for a, b in zip(encrypted, key, strict=True)).decode()


def load_browsecomp() -> list[Task]:
    return [
        Task(
            id=f"browsecomp-{index:04d}",
            question=decrypt(row["problem"], row["canary"]),
            answer=decrypt(row["answer"], row["canary"]),
            metadata={"problem_topic": row["problem_topic"]},
        )
        for index, row in enumerate(rows(BROWSECOMP))
    ]


def load_dsqa() -> list[Task]:
    return [
        Task(
            id=f"dsqa-{index:03d}",
            question=row["problem"],
            answer=row["answer"],
            metadata={
                "answer_type": row["answer_type"],
                "problem_category": row["problem_category"],
            },
        )
        for index, row in enumerate(rows(DSQA))
    ]


def load_aao() -> list[Task]:
    return [
        Task(
            id=f"aao-{row['question_id']}",
            question=row["question"],
            answer=row["answer"],
            metadata={k: row[k] for k in ("domain", "topic", "subtopic")},
        )
        for row in rows(AAO)
    ]


def load_frames() -> list[Task]:
    return [
        Task(
            id=f"frames-{int(row['']):03d}",
            question=row["Prompt"],
            answer=row["Answer"],
            metadata={"reasoning_types": row.get("reasoning_types", "")},
        )
        for row in rows(FRAMES, delimiter="\t")
    ]


LOADERS = {
    "aa_omniscience": load_aao,
    "browsecomp": load_browsecomp,
    "dsqa": load_dsqa,
    "frames": load_frames,
}


@cache
def tasks(benchmark: str) -> dict[str, Task]:
    return {task.id: task for task in LOADERS[benchmark]()}


def set_names(benchmark: str) -> list[str]:
    return sorted(path.stem for path in (SETS / benchmark).glob("*.txt"))


def set_ids(benchmark: str, name: str) -> list[str]:
    if name not in set_names(benchmark):
        raise ValueError(
            f"no set {name!r} for {benchmark}; choose from {', '.join(set_names(benchmark))}"
        )
    return (SETS / benchmark / f"{name}.txt").read_text().split()
