"""The chat page users see. It contains no RAG logic: it only sends the question
to our FastAPI backend (POST /ask) and shows the JSON reply nicely.

Two collections ("corpora"):
  - Kestrel handbook: a synthetic HR handbook (3 versions) + an IT policy (the learning corpus)
  - pandas docs: real pandas user-guide pages and release notes for 1.5 → 2.2

Run (with the API already running on port 8000):
    .venv/bin/streamlit run ui/chat.py
"""
import re

import requests
import streamlit as st

API = "http://localhost:8000"
CORPORA = {"handbook": "📘 Kestrel handbook (HR + IT policy)", "pandas": "🐼 pandas docs (1.5 → 2.2)"}
EXAMPLES = {
    "handbook": ["How many vacation days do I get?", "How many vacation days did I get in 2024?",
                 "Can I get my gym membership reimbursed?", "How much is the home office stipend?",
                 "What changed in the last handbook update?", "What is the dress code?"],
    "pandas": ["What is the frequency alias for hourly data?", "Can I still use DataFrame.append?",
               "How do I enable Copy-on-Write?", "How do I read an Excel file with the calamine engine?",
               "How do I use the dtype_backend argument?", "Which method replaces DataFrame.applymap?"],
}
PANDAS_VERSIONS = ["latest (2.2)", "2.2", "2.1", "2.0", "1.5"]
STATUS_BADGE = {"current": "🟢 current", "superseded": "⚪ superseded", "upcoming": "🔵 upcoming"}

st.set_page_config(page_title="Version-aware Document Assistant", page_icon="📄")
st.title("📄 Version-aware Document Assistant")
st.caption("Answers use the document version in force on the date (or library version) you ask about, "
           "name that version, and cite their sources.")

# ---- Sidebar: settings ----
with st.sidebar:
    corpus = st.radio("Documents", list(CORPORA), format_func=CORPORA.get)
    if corpus != st.session_state.get("corpus"):        # switching collection starts a fresh chat
        st.session_state.corpus, st.session_state.messages = corpus, []
    pandas_version = None
    if corpus == "pandas":
        pick = st.selectbox("My pandas version", PANDAS_VERSIONS,
                            help="Used when your question doesn't name a version itself.")
        pandas_version = None if pick.startswith("latest") else pick

    st.divider()
    version_aware = st.toggle("Version-aware search", value=True,
                              help="On: only search versions in force on the question's date. "
                                   "Off: plain RAG, all versions mixed (the baseline).")
    hybrid = st.toggle("Hybrid search (meaning + keywords)", value=True, disabled=not version_aware,
                       help="Also run a keyword search and merge the two rankings (Stage 12b).")
    k = st.slider("Chunks to retrieve", 1, 10, 5)
    if st.button("Clear chat"):
        st.session_state.messages = []

    st.divider()
    try:
        h = requests.get(f"{API}/health", timeout=3).json()
        counts = h.get("chunks_per_corpus", {})
        st.success(f"Backend connected · {counts.get(corpus, h['chunks_in_database'])} chunks in this collection")
    except requests.RequestException:
        st.error("API not reachable. Start it with:\n\n`.venv/bin/uvicorn app.api:app`")

    st.markdown("**Try:**")
    clicked = None
    for ex in EXAMPLES[corpus]:
        if st.button(ex, key=f"ex-{ex}", use_container_width=True):
            clicked = ex


def version_name(s: dict) -> str:
    return s.get("label") or f"v{s['version']}"


def show_changes(changes: list[dict]) -> None:
    icons = {"added": "🟢 added", "removed": "🔴 removed", "modified": "🟡 modified"}
    with st.expander(f"Change log: {len(changes)} changes"):
        for c in changes:
            st.markdown(f"**[{c['number']}] {c['section']}** · {icons.get(c['change_type'], c['change_type'])}  \n"
                        f"<small>{c['summary']}</small>", unsafe_allow_html=True)


def show_sources(sources: list[dict]) -> None:
    cited = [s for s in sources if s["cited"]]
    if cited:
        st.markdown(" ".join(
            f"`[{s['number']}] {s['title'].replace('Kestrel Analytics ', '')} · {version_name(s)} · {s['section'][:40]}`"
            for s in cited))
    with st.expander(f"All {len(sources)} sources the assistant was given"):
        for s in sources:
            badge = "✅ cited" if s["cited"] else "not cited"
            status = "" if s.get("label") else STATUS_BADGE.get(s.get("status") or "", s.get("status") or "")
            dates = f"released {s['effective_from']}" if s.get("label") else \
                f"in force {s['effective_from']} → {s['effective_to'] or 'now'}"
            st.markdown(f"**[{s['number']}] {s['title']} — {version_name(s)}** {status}  \n"
                        f"<small>{dates} · {s['section']} · {badge}</small>", unsafe_allow_html=True)
            st.caption(s["text"].split("\n", 1)[-1][:700])


def footer(data: dict) -> str:
    """One small line saying HOW the answer was produced."""
    if data.get("changes"):
        return "📝 Answered from the change log"
    if data.get("mode") == "plain":
        return "🔎 Plain search: all versions mixed (baseline)"
    search = "hybrid search + reranker" if data.get("hybrid") else "meaning search"
    if data.get("library_version"):
        return f"🐼 Answered for pandas {data['library_version']} (docs as of its release, {data['as_of']}) · {search}"
    where = "from your question" if data.get("as_of_from_question") else "today"
    note = f"🔎 Searched documents in force on {data['as_of']} ({where}) · {search}"
    if data.get("conflicts"):
        note = f"⚠️ {len(data['conflicts'])} conflict(s) between current documents · " + note
    return note


# ---- Chat history (kept while the page is open) ----
if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"], unsafe_allow_html=True)
        if m.get("sources"):
            show_sources(m["sources"])
        if m.get("changes"):
            show_changes(m["changes"])

# ---- New question (typed, or an example button) ----
placeholder = "Ask about pandas…" if corpus == "pandas" else "Ask about company policies…"
question = st.chat_input(placeholder) or clicked
if question:
    sent = question
    # "My pandas version" applies only when the question doesn't name a version itself
    if pandas_version and not re.search(r"\b\d\.\d+\b", question):
        sent = f"{question.rstrip('?')} in pandas {pandas_version}?"
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching the documents…"):
            try:
                r = requests.post(f"{API}/ask", json={"question": sent, "k": k, "corpus": corpus,
                                                      "version_aware": version_aware, "hybrid": hybrid},
                                  timeout=180)
                r.raise_for_status()
                data = r.json() | {"hybrid": hybrid and version_aware}
                text, sources, changes = data["answer"], data["sources"], data.get("changes", [])
                text += f"\n\n<sub>{footer(data)}</sub>"
            except requests.RequestException as e:
                text, sources, changes = f"⚠️ Could not reach the backend: {e}", [], []
        st.markdown(text, unsafe_allow_html=True)
        if sources:
            show_sources(sources)
        if changes:
            show_changes(changes)
    st.session_state.messages.append({"role": "assistant", "content": text, "sources": sources, "changes": changes})
