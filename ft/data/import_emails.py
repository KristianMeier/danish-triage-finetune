"""Importér rigtige e-mails som kandidater til testsættet (uden label-forslag).

Input er en CSV med kolonnerne emne, afsender, modtaget (ÅÅÅÅ-MM-DD) og tekst.
Rigtige mails med personoplysninger ligger kun i data/ (som ikke er i git) og må aldrig udgives.

Brug:
    uv run python -m ft.data.import_emails mails.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

from ft import config
from ft.data.io import read_models, utf8_console, write_models
from ft.schema import Email, TestCandidate


def import_csv(src: Path, out: Path) -> int:
    existing = {c.id: c for c in read_models(out, TestCandidate)}
    added = 0
    with src.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            email = Email(
                emne=row["emne"], afsender=row["afsender"], modtaget=row["modtaget"],
                tekst=row["tekst"],
            )
            cid = "r-" + hashlib.sha1(email.as_prompt().encode()).hexdigest()[:10]
            if cid not in existing:
                existing[cid] = TestCandidate(id=cid, email=email, kilde="rigtig")
                added += 1
    write_models(out, existing.values())
    return added


def main() -> None:
    utf8_console()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("csv", type=Path)
    p.add_argument("--out", type=Path, default=config.TEST_CANDIDATES)
    a = p.parse_args()
    print(f"Tilføjede {import_csv(a.csv, a.out)} mails til {a.out}")


if __name__ == "__main__":
    main()
