"""Lagring for labeling-værktøjet. Holdt adskilt fra UI'et, så det kan testes."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from ft import config
from ft.data.io import read_models, write_models
from ft.schema import FIELD_NAMES, LabeledExample, TestCandidate, Triage


@dataclass
class Store:
    candidates_path: Path = config.TEST_CANDIDATES
    testset_path: Path = config.TESTSET
    discarded_path: Path = config.TEST_DISCARDED

    def candidates(self) -> list[TestCandidate]:
        return read_models(self.candidates_path, TestCandidate)

    def labeled(self) -> dict[str, LabeledExample]:
        return {ex.id: ex for ex in read_models(self.testset_path, LabeledExample)}

    def discarded(self) -> dict[str, TestCandidate]:
        return {c.id: c for c in read_models(self.discarded_path, TestCandidate)}

    def save_label(self, cand: TestCandidate, label: Triage, kommentar: str = "") -> LabeledExample:
        ex = LabeledExample(
            id=cand.id,
            email=cand.email,
            label=label,
            kilde=cand.kilde,
            forslag_model=cand.forslag_model,
            ændret_fra_forslag=changed_fields(cand.forslag, label),
            kommentar=kommentar.strip(),
            labeled_at=datetime.now().astimezone(),
        )
        labeled = self.labeled()
        labeled[cand.id] = ex
        write_models(self.testset_path, labeled.values())
        self._drop_discarded(cand.id)
        return ex

    def discard(self, cand: TestCandidate) -> None:
        discarded = self.discarded()
        discarded[cand.id] = cand
        write_models(self.discarded_path, discarded.values())
        labeled = self.labeled()
        if labeled.pop(cand.id, None) is not None:
            write_models(self.testset_path, labeled.values())

    def _drop_discarded(self, cid: str) -> None:
        discarded = self.discarded()
        if discarded.pop(cid, None) is not None:
            write_models(self.discarded_path, discarded.values())


def changed_fields(forslag: Triage | None, label: Triage) -> dict[str, bool] | None:
    """Hvilke dele af Claudes forslag mennesket rettede. Bruges til at måle forslagenes kvalitet."""
    if forslag is None:
        return None
    out = {
        "kategori": forslag.kategori != label.kategori,
        "hastighed": forslag.hastighed != label.hastighed,
        "opsummering": forslag.opsummering != label.opsummering,
    }
    for name in FIELD_NAMES:
        out[name] = getattr(forslag.felter, name) != getattr(label.felter, name)
    return out
