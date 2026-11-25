#!/usr/bin/env python3
"""💬 Ask AI — a question in plain words about the open project (its samples,
their records, what is linked and what has been analysed), answered by an AI
model from those records only (:mod:`pyDataOrg.ask`).

The general app's own page: a project app (``PYDATAORG_APP``) does not get
it (``Home.py``). The model is the first of :func:`pyDataOrg.ask.backends`
— the user's ``ask.json`` (a local vLLM server first), then the command-line
tools. Nothing is written to the organizer.
"""

import streamlit as st

from pyDataOrg import ask
from pyDataOrg.web_app.state import require_workbench

HISTORY = "org_ask_history"
PENDING = "org_ask_pending"
BACKENDS = "org_ask_backends"
#: Characters of records a question takes along, at most.
CONTEXT_CHARS = 60_000

st.title("💬 Ask AI")
st.caption("Questions about the open project — its samples, their records, what is "
           "linked and what has been analysed — answered by an AI model from the "
           "organizer's records only. Nothing is written.")

if not ask.enabled():
    st.info("Asking is off here. A GUI started with a password does not ask unless its "
            "owner says so — the model runs on the account of whoever started it. "
            "Start it with `./run PORT PASSWORD --ask` (or `dataorg gui PORT PASSWORD "
            "--ask`, i.e. `PYDATAORG_ASK=1`).", icon="🔒")
    st.stop()

workbench = require_workbench()

if BACKENDS not in st.session_state:        # `ollama list` and friends: once
    st.session_state[BACKENDS] = ask.backends()
found = st.session_state[BACKENDS]
if not found:
    st.warning("No AI model is configured here: none listed in `ask.json` "
               "(`PYDATAORG_ASK_CONFIG`, `~/.config/pyDataOrg/ask.json` or "
               "`~/.config/guihub/ask.json`), and no codex, claude, gemini or ollama.",
               icon="⚠️")
    st.stop()


def _examples(workbench) -> dict:
    """Example questions: a short label on the button, the question it asks."""
    ids = workbench.project.sample_ids()
    sample = ids[0] if ids else "the first sample"
    return {
        "What is in this project?":
            "Summarise this project: how many samples, which stages and techniques, "
            "what has been analysed, and what is selected.",
        "One sample, the whole story":
            f"For {sample}: what are its records, stage by stage, which data are "
            "linked to it and what did its kept analyses find?",
        "What is missing?":
            "Which samples have no linked data for a technique the others have, or no "
            "kept analysis yet? A table: sample, what is missing.",
    }


def _show(entry: dict) -> None:
    with st.chat_message("user"):
        st.markdown(entry["question"])
    answer = entry["answer"]
    with st.chat_message("assistant"):
        if answer["error"]:
            st.error(answer["error"], icon="🚫")
        if answer["text"]:
            st.markdown(answer["text"])
        named = (f" · full records of {', '.join(answer['samples'])}"
                 if answer["samples"] else "")
        st.caption(f"{entry['model']} · {answer['seconds']:.0f} s · answered from the "
                   f"records ({len(answer['context']):,} characters){named}")
        with st.expander("What the model was given"):
            st.code(answer["context"], language=None)


labels = {b.key: b.label for b in found}
left, right = st.columns([3, 1], vertical_alignment="bottom")
key = left.selectbox("Model", list(labels), format_func=labels.get, key="org_ask_model",
                     help="The models configured here, for the account running this "
                          "GUI; the first is the default. List your own in "
                          "~/.config/pyDataOrg/ask.json (see pyDataOrg.ask).")
if right.button("Clear the conversation", key="org_ask_clear", width="stretch"):
    st.session_state[HISTORY] = []

columns = st.columns(3)
for k, (label, example) in enumerate(_examples(workbench).items()):
    if columns[k % 3].button(label, key=f"org_ask_ex_{k}", width="stretch",
                             help=example):
        st.session_state[PENDING] = example

history = st.session_state.setdefault(HISTORY, [])
for entry in history:
    _show(entry)

typed = st.chat_input("Ask about the project …", key="org_ask_input")
question = typed or st.session_state.pop(PENDING, None)
if question:
    backend = next(b for b in found if b.key == key)
    with st.chat_message("user"):
        st.markdown(question)
    records = ask.organizer_context(workbench, question=question,
                                    sections=ask.project_sections(workbench),
                                    max_chars=CONTEXT_CHARS)
    named = ask.mentioned(question, workbench.project.sample_ids())
    with st.spinner(f"Asking {backend.label} …"):
        answer = ask.ask(question, records, backend=backend, samples=named,
                         project=f"the project {workbench.project.config.name}",
                         history=[(e["question"], e["answer"]["text"]) for e in history])
    history.append({"question": question, "model": backend.label,
                    "answer": answer.as_dict()})
    st.rerun()
