"""Labeling-værktøj til testsættet.

Start:
    uv run streamlit run ft/label/app.py
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st
from pydantic import ValidationError

from ft.label.store import Store
from ft.schema import Felter, Hastighed, Kategori, TestCandidate, Triage

GUIDE = (Path(__file__).resolve().parent.parent / "prompts" / "labeling_guide.md").read_text(
    encoding="utf-8"
)
KATEGORIER = [k.value for k in Kategori]
HASTIGHEDER = [h.value for h in Hastighed]

st.set_page_config(page_title="Labeling: dansk triage", layout="wide")
store = Store()
candidates = store.candidates()
labeled = store.labeled()
discarded = store.discarded()

if not candidates:
    st.error(
        f"Ingen kandidater i {store.candidates_path}. Kør først "
        "`uv run python -m ft.data.generate_testset` eller `ft.data.import_emails`."
    )
    st.stop()

# --- Sidebar: fremskridt og filter -------------------------------------------------
with st.sidebar:
    n_done = len(labeled) + len(discarded)
    st.metric("Labelet", f"{len(labeled)} / {len(candidates)}")
    st.caption(f"Kasseret: {len(discarded)}")
    st.progress(n_done / len(candidates))
    view = st.radio("Vis", ["Mangler", "Labelet", "Kasseret", "Alle"], horizontal=True)
    show_forslag = st.toggle(
        "Udfyld med Claudes forslag",
        value=True,
        help="Slå fra for at labele blindt. Det tager længere tid, men mindsker risikoen "
        "for, at testsættet bliver farvet af Claudes egne svar.",
    )
    with st.expander("Labeling-guide"):
        st.markdown(GUIDE)


def status(c: TestCandidate) -> str:
    if c.id in labeled:
        return "Labelet"
    if c.id in discarded:
        return "Kasseret"
    return "Mangler"


pool = [c for c in candidates if view == "Alle" or status(c) == view]
if not pool:
    st.success("Intet at vise her. Skift filter i sidebaren.")
    st.stop()

if "idx" not in st.session_state:
    st.session_state.idx = 0
st.session_state.idx = min(st.session_state.idx, len(pool) - 1)

nav1, nav2, nav3 = st.columns([1, 6, 1])
if nav1.button("◀ Forrige", disabled=st.session_state.idx == 0):
    st.session_state.idx -= 1
    st.rerun()
if nav3.button("Næste ▶", disabled=st.session_state.idx >= len(pool) - 1):
    st.session_state.idx += 1
    st.rerun()
cand = pool[st.session_state.idx]
nav2.caption(f"{st.session_state.idx + 1} af {len(pool)} · {cand.id} · {status(cand)} · {cand.kilde}")

# --- Mailen ----------------------------------------------------------------------
left, right = st.columns([3, 2])
with left:
    e = cand.email
    st.markdown(f"**Emne:** {e.emne}  \n**Fra:** {e.afsender}  \n**Modtaget:** {e.modtaget}")
    st.text(e.tekst)
    if cand.spec:
        with st.expander("Generator-specifikation"):
            st.json(cand.spec)

# --- Formularen ------------------------------------------------------------------
existing = labeled.get(cand.id)
if existing is not None:
    start: Triage | None = existing.label
elif show_forslag:
    start = cand.forslag
else:
    start = None


def _s(v) -> str:
    return "" if v is None else str(v)


with right, st.form(key=f"form-{cand.id}"):
    kategori = st.radio(
        "Kategori",
        KATEGORIER,
        index=KATEGORIER.index(start.kategori.value) if start else None,
        horizontal=True,
    )
    hastighed = st.radio(
        "Hastighed",
        HASTIGHEDER,
        index=HASTIGHEDER.index(start.hastighed.value) if start else None,
        horizontal=True,
    )
    f = start.felter if start else None
    c1, c2 = st.columns(2)
    ordrenummer = c1.text_input("Ordrenummer", _s(f and f.ordrenummer))
    kundenummer = c2.text_input("Kundenummer", _s(f and f.kundenummer))
    beløb = c1.text_input("Beløb", _s(f and f.beløb), help="Fx 1299.5 eller 1.299,50")
    dato = c2.text_input("Dato (ÅÅÅÅ-MM-DD)", _s(f and f.dato))
    opsummering = st.text_area("Opsummering (én sætning)", _s(start and start.opsummering))
    kommentar = st.text_input("Kommentar (valgfri)", existing.kommentar if existing else "")
    b1, b2 = st.columns(2)
    gem = b1.form_submit_button("Gem og næste", type="primary")
    kassér = b2.form_submit_button("Kassér mailen")

if kassér:
    store.discard(cand)
    st.toast(f"{cand.id} kasseret")
    st.rerun()

if gem:
    try:
        if kategori is None or hastighed is None:
            raise ValueError("Vælg kategori og hastighed.")
        label = Triage(
            kategori=kategori,
            hastighed=hastighed,
            felter=Felter(
                ordrenummer=ordrenummer,
                kundenummer=kundenummer,
                beløb=beløb,
                dato=dato,
            ),
            opsummering=opsummering,
        )
    except (ValidationError, ValueError) as err:
        st.error(f"Ikke gemt: {err}")
    else:
        store.save_label(cand, label, kommentar)
        if view == "Alle" or view == "Labelet":
            st.session_state.idx += 1
        st.toast(f"{cand.id} gemt")
        st.rerun()
