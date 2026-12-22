import streamlit as st
from core import benchmark_panel, styles
from core.ui_components import page_header
from core.state import PRESETS, PROVIDERS, backend_config, backend_defaults, preset_of, safe
c = st.session_state.cfg
head, switch = st.columns([3, 1], vertical_alignment="bottom")
with head:
    page_header("Settings", "Configuration", "Language model, answer quality and grounding thresholds.", "settings")
view = switch.segmented_control("View", ["General", "Advanced"], default="General", required=True,
                                key="settings_view", label_visibility="collapsed")

# the provider stays on both views: switch when the daily tokens of one run out
st.subheader("Language model")
c["provider"] = st.radio("Provider", PROVIDERS, index=PROVIDERS.index(c["provider"]),
                         help="Groq and OpenAI run in the cloud (an API key in .env). Ollama runs on this "
                              "computer: nothing leaves it, but it is slower. If one provider's daily limit "
                              "is used up, pick another one here.")

if view == "General":
    st.subheader("Answer quality")
    INFO = {
        "Low": (":material/bolt: Fast", "Fewest course excerpts and no grounding check. Quickest answers and the "
                          "fewest tokens: good when the daily limit is running low."),
        "Medium": (":material/balance: Balanced", "The recommended setting: enough excerpts for most questions, and every "
                                 "Q&A answer is checked against the material (the Grounded / Unsupported label)."),
        "High": (":material/target: Thorough", "The most excerpts: fuller answers to broad questions that span several "
                               "pages, but slower and uses the most tokens."),
    }
    now = preset_of(c)
    pick = st.segmented_control("Answer quality", list(PRESETS), default=now,
                                format_func=lambda p: f"{INFO[p][0]} · {p}", key=f"preset_{now}",
                                label_visibility="collapsed")
    if pick and pick != now:
        c.update(PRESETS[pick]); st.rerun()
    if now:
        p = PRESETS[now]
        chunk = (safe(backend_config) or {}).get("chunk_size", 500)
        tokens = p["top_k_context"] * chunk * (2 if p["score_faithfulness"] else 1)
        with st.container(border=True, key="card_preset"):
            st.markdown(f"**{INFO[now][0]}**: {INFO[now][1]}")
            st.caption(f"Q&A: {p['top_k_context']} excerpts out of the {p['top_k_candidates']} best matches · "
                       f"grounding check {'on' if p['score_faithfulness'] else 'off'} · "
                       f"Study Buddy: {p['study_top_k']} excerpts · about {tokens:,} tokens of course text "
                       "per Q&A question")
    else:
        st.info("Custom settings are in use (changed in **Advanced**). Pick a level above to go back to a preset.")
    st.caption("Everything else (thresholds, benchmark) is under **Advanced**, top right.")

else:
    retrieval, bench = st.tabs([":material/tune: Retrieval and thresholds", ":material/monitoring: Benchmark"])
    with retrieval:
        st.subheader("Retrieval")
        a, b = st.columns(2)
        c["top_k_candidates"] = a.slider("Candidate chunks (similarity search)", 5, 30, c["top_k_candidates"])
        c["top_k_context"] = b.slider("Context chunks (after reranking)", 1, 8, c["top_k_context"])
        a, b = st.columns(2)
        c["study_top_k"] = a.slider("Study Buddy excerpts per question", 1, 8, c["study_top_k"])
        c["score_faithfulness"] = b.toggle("Grounding check on Q&A answers", c["score_faithfulness"],
                                           help="One extra LLM call per answer: the Grounded / Unsupported label.")
        st.subheader("Thresholds")
        c["conf_threshold"] = st.slider("STT confidence threshold (flags transcript segments to correct)", 0.0, 1.0, c["conf_threshold"], 0.05)
        t1, t2 = st.columns(2)
        c["th_grounded"] = t1.number_input("Grounded threshold", 0.0, 1.0, c["th_grounded"], 0.05)
        c["th_partial"] = t2.number_input("Partially grounded threshold", 0.0, 1.0, c["th_partial"], 0.05)
        st.subheader("Indexing (config.yaml)")
        bk = safe(backend_config)
        if bk:
            st.caption("These are fixed when materials are indexed. Change them in config.yaml and re-index; "
                       "the index refuses to mix embedding models.")
            st.table({"Embedding model": [bk["embedding_model"]], "Reranker": [bk["reranker_model"]],
                      "Chunk size (tokens)": [bk["chunk_size"]], "Overlap (tokens)": [bk["chunk_overlap"]],
                      "Video STT": [f"faster-whisper ({bk['whisper_model']})"]})
        if st.button("Reset to defaults"):
            st.session_state.cfg = backend_defaults(); st.rerun()
    with bench:
        benchmark_panel.render()

# --- personalization: the main topics of each document (one LLM call per document, once) ---
st.subheader("Topics")
st.caption("Practice answers are grouped by topic on My Results and the weakest topics are suggested on the "
           "Overview. The topics of each document are listed once by the language model from a few short "
           "excerpts; similar topics of a course share one name. Documents added later need **List topics** again.")
from core import api_client as api  # noqa: E402
from core.state import cached_courses  # noqa: E402
courses = safe(cached_courses) or []
if courses:
    t1, t2, t3 = st.columns([3, 1, 1], vertical_alignment="bottom")
    tc = t1.selectbox("Course", [x["course"] for x in courses], key="topics_course")
    new = t2.button("List topics", icon=":material/category:", width="stretch",
                    help="For the documents of this course that have no topics yet")
    again = t3.button("Re-list all", icon=":material/refresh:", width="stretch",
                      help="List the topics of every document of this course again (replaces the current "
                           "ones). Answers given before are matched to the new topics.")
    if new or again:
        with st.spinner("Reading a few excerpts of each document…"):
            r = safe(api.extract_topics, tc, None, c["provider"], again)
        if r is not None:
            if r["failed"]:
                st.warning("Could not list topics for: " + ", ".join(f"{d} ({e})" for d, e in r["failed"].items()))
            if r["topics"]:
                st.success(f"Topics listed for {len(r['topics'])} document(s); "
                           f"{r.get('retagged', 0)} earlier question(s) matched to them.")
            elif not r["failed"]:
                st.info("Every document of this course already has its topics.")
    listed = safe(api.topics, tc) or []
    if listed:
        by_topic = {}
        for t in listed:
            row = by_topic.setdefault(t["topic"], {"Topic": t["topic"], "Lectures": set(), "Documents": []})
            if t["lecture"]:
                row["Lectures"].add(t["lecture"])
            row["Documents"].append(t["document"])
        rows = [{**r, "Lectures": ", ".join(map(str, sorted(r["Lectures"]))), "Documents": ", ".join(r["Documents"])}
                for r in by_topic.values()]
        st.caption(f"{len(rows)} topics from {len({t['document'] for t in listed})} documents")
        st.dataframe(rows, hide_index=True, width="stretch",
                     column_config={"Topic": st.column_config.TextColumn(width="medium"),
                                    "Lectures": st.column_config.TextColumn(width="small"),
                                    "Documents": st.column_config.TextColumn(width="large")})
    else:
        st.caption("No topics listed for this course yet.")
else:
    st.caption("Upload course material first.")
