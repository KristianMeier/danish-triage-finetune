"""Læs og skriv JSONL med pydantic-modeller."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

M = TypeVar("M", bound=BaseModel)


def iter_jsonl(path: Path) -> Iterator[tuple[int, dict]]:
    """Giver (linjenummer, objekt) for hver ikke-tom linje."""
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if line.strip():
                yield lineno, json.loads(line)


def read_models(path: Path, model: type[M]) -> list[M]:
    if not path.exists():
        return []
    return [model.model_validate(obj) for _, obj in iter_jsonl(path)]


def dump_line(obj: BaseModel) -> str:
    return obj.model_dump_json() + "\n"


def append_model(path: Path, obj: BaseModel) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(dump_line(obj))


def write_models(path: Path, objs: Iterable[BaseModel]) -> None:
    """Skriver atomisk (temp-fil + replace), så en afbrudt gemning ikke ødelægger filen."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for obj in objs:
                f.write(dump_line(obj))
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def utf8_console() -> None:
    """Skriv UTF-8 til konsollen. Windows bruger ellers cp1252, som ikke kan vise fx '≈'."""
    import sys

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
