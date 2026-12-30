"""ResearchPilot — Streamlit app.   Run:  streamlit run streamlit_app.py"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "backend"))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

st.set_page_config(page_title="ResearchPilot", page_icon="🧠", layout="wide")

from app import agents, embeddings, llm, services  # noqa: E402
from app.config import DATA_DIR, EMBED_MODEL  # noqa: E402
from app.graph import AGENTS, run_research  # noqa: E402
from app.sources import SOURCE_NAMES, discover, parse_upload  # noqa: E402
from app.store import Workspace  # noqa: E402

# ------------------------------------------------------------------ style
st.markdown("""
<style>
.block-container {padding-top: 3.2rem; max-width: 1240px;}
.rp-head {display:flex; align-items:center; gap:14px; padding-bottom:14px; border-bottom:1px solid #283150; margin-bottom:10px;}
.rp-logo {width:50px; height:50px; border-radius:12px; display:grid; place-items:center; font-size:26px;
  background:linear-gradient(135deg,#7c6cf6,#6d4fe8); box-shadow:0 6px 24px rgba(124,108,246,.35);}
.rp-name {font-size:21px; font-weight:700;} .rp-sub {color:#98a2bd; font-size:14px;}
.rp-pill {margin-left:auto; padding:5px 12px; border-radius:999px; font-size:13px; font-weight:600;}
.rp-ok {background:rgba(34,197,94,.12); color:#22c55e;} .rp-warn {background:rgba(249,115,22,.15); color:#f97316;}
.rp-card {background:#161d31; border:1px solid #283150; border-radius:14px; padding:14px 16px; margin-bottom:10px; min-height:134px;}
.rp-card .n {font-family:monospace; color:#a855f7; font-size:13px;} .rp-card b {display:block; margin:3px 0;}
.rp-card span {color:#98a2bd; font-size:14px;}
.rp-step {padding:7px 0; font-size:16px;} .rp-step small {color:#98a2bd; display:block; margin-left:34px; font-size:13px;}
.rp-badge {display:inline-block; font-size:12px; font-weight:600; padding:2px 9px; border-radius:999px; margin-right:6px;}
.b-high,.b-supported,.b-supports {background:rgba(34,197,94,.14); color:#22c55e;}
.b-medium,.b-partially_supported,.b-neutral {background:rgba(249,115,22,.15); color:#f97316;}
.b-low,.b-weak,.b-contradicted,.b-contradicts,.b-insufficient_evidence {background:rgba(239,68,68,.14); color:#fca5a5;}
.src-arXiv {color:#fca5a5;} .src-OpenAlex {color:#7dd3fc;} .src-SemanticScholar {color:#fcd34d;} .src-Upload {color:#86efac;}
div.stButton > button[kind="primary"], div.stFormSubmitButton > button[kind="primary"] {
  background:linear-gradient(90deg,#8b5cf6,#9d4ef5); border:0; border-radius:999px; font-weight:600;}
.stTabs [data-baseweb="tab-list"] {gap:4px; flex-wrap:wrap;}
.stTabs [data-baseweb="tab"] {font-size:15px; padding:8px 16px;}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def get_workspace():
    return Workspace(DATA_DIR / "workspace.json")


ws = get_workspace()
ss = st.session_state
for k, v in {"question": "What are the current research gaps in explainable AI?", "seen_uploads": set(),
             "open_panels": {}, "qa_history": [], "pdf_history": {}}.items():
    ss.setdefault(k, v)

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("### 🔑 Groq API key")
    default_key = llm._api_key
    try:
        default_key = default_key or st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        pass
    key = st.text_input("Paste your key (gsk_…)", value=default_key, type="password",
                        help="Loaded from .env if present. Free key: console.groq.com/keys")
    llm.set_api_key(key)
    st.caption("✅ Key set" if llm.is_configured() else "⚠️ No key yet — AI features need it.")
    st.divider()
    models = llm.active_models()
    st.markdown(f"**Reasoning model:** `{models['main']}`  \n**Fast model:** `{models['fast']}`")
    st.caption("If Groq retires a model, the app switches to an available one automatically.")
    st.divider()
    emb = embeddings.status()
    st.markdown("**Retrieval engine**")
    st.caption(ws.retrieval_mode() if emb["enabled"] else
               f"TF-IDF for now · SciBERT model loads on first search ({EMBED_MODEL.split('/')[-1]})"
               if emb["reason"] == "not loaded yet" else f"TF-IDF · {emb['reason']}")


# ------------------------------------------------------------------ helpers
def cite_md(text: str, papers: list[dict]) -> str:
    """Turn [P1] / [P1, P3] into markdown links."""
    def repl(m):
        parts = []
        for lab in re.split(r"\s*[,;]\s*", m.group(1)):
            p = next((x for x in papers if x["label"] == lab), None)
            parts.append(f"[{lab}]({p['url']})" if p and p.get("url") else lab)
        return "[" + ", ".join(parts) + "]"
    return re.sub(r"\[((?:P\d+)(?:\s*[,;]\s*P\d+)*)\]", repl, text or "")


def safe(fn, *args, spinner="Working…", **kw):
    try:
        with st.spinner(spinner):
            return fn(*args, **kw)
    except llm.LLMError as e:
        st.error(str(e))
    except Exception as e:
        st.error(f"{type(e).__name__}: {e}")
    return None


def need_key() -> bool:
    if not llm.is_configured():
        st.warning("Paste your Groq API key in the sidebar first.")
        return True
    return False


def paper_label(p: dict) -> str:
    return f"{p['title'][:90]} ({p.get('year') or 'n.d.'}, {p.get('source')})"


def sources_list(sources: list[dict]):
    for p in sources:
        t = f"[{p['title']}]({p['url']})" if p.get("url") else p["title"]
        st.markdown(f"**{p['label']}** · {t} <small>· {p.get('source')} · {p.get('year') or 'n.d.'} · "
                    f"relevance {p['score']}</small>", unsafe_allow_html=True)


def toggle(key):
    ss.open_panels[key] = not ss.open_panels.get(key, False)


# ------------------------------------------------------------------ header
ok = llm.is_configured()
st.markdown(f"""<div class="rp-head"><div class="rp-logo">🧠</div>
<div><div class="rp-name">ResearchPilot</div><div class="rp-sub">AI-powered research intelligence</div></div>
<div class="rp-pill {'rp-ok' if ok else 'rp-warn'}">● {'Groq connected' if ok else 'Add Groq key in sidebar'}</div></div>""",
            unsafe_allow_html=True)
st.title("Research Workspace")
st.caption("Discover. Understand. Compare. Innovate.")

tabs = st.tabs(["Overview", "Papers", "Ask & Verify", "PDF Assistant", "AI Research", "Literature Review",
                "Insights & ML"])
(t_over, t_papers, t_ask, t_pdf, t_research, t_review, t_ins) = tabs
all_papers = ws.list()

# ================================================================== OVERVIEW
with t_over:
    c = st.columns(4)
    c[0].metric("Papers in workspace", len(all_papers))
    c[1].metric("Research runs", ws.meta.get("runs", 0))
    c[2].metric("Paper sources", 4, help="arXiv · Semantic Scholar · OpenAlex · your uploads")
    c[3].metric("AI agents", len(AGENTS), help="LangGraph multi-agent workflow")

    st.subheader("How ResearchPilot works")
    st.caption("Machine learning + deep learning + NLP + RAG + multi-agent AI, all on one Groq key.")
    features = [
        ("Collect papers", "arXiv, Semantic Scholar, OpenAlex + PDF uploads"),
        ("Read & understand", "PDF text extraction and smart chunking"),
        ("ML analysis", "K-Means topic discovery + Logistic Regression topic classifier"),
        ("Deep learning", "SciBERT-based SPECTER embeddings (Sentence Transformers)"),
        ("Semantic search", "FAISS vector search fused with TF-IDF (hybrid RAG)"),
        ("Question answering", "Cited answers over your papers, plus a Smart PDF Assistant"),
        ("Gaps & evidence", "LangGraph agents find gaps and verify them against the papers"),
        ("Reviews & proposals", "Literature review and research proposal generation"),
    ]
    for row in (features[:4], features[4:]):
        cols = st.columns(4)
        for col, (i, (name, desc)) in zip(cols, [(features.index(f), f) for f in row]):
            col.markdown(f'<div class="rp-card"><span class="n">0{i + 1}</span><b>{name}</b><span>{desc}</span></div>',
                         unsafe_allow_html=True)

    st.subheader("Agent workflow (LangGraph)")
    st.graphviz_chart("""digraph { rankdir=LR; bgcolor="transparent";
      node [shape=box, style="rounded,filled", fillcolor="#1b2340", color="#8b5cf6", fontcolor="#e8eaf2", fontname="Helvetica", fontsize=11];
      edge [color="#98a2bd", fontcolor="#98a2bd", fontname="Helvetica", fontsize=9];
      Planner -> Retrieval -> Analysis -> Gaps -> Evidence -> Report;
      Evidence -> Retrieval [label="low confidence:\\nrefine", style=dashed, color="#f97316", fontcolor="#f97316"]; }""",
                    width="stretch")

    st.subheader("Try a research question")
    examples = ["What are the current research gaps in explainable AI?",
                "How do retrieval-augmented generation methods reduce hallucination?",
                "What are the open problems in AI for healthcare diagnosis?",
                "Compare parameter-efficient fine-tuning methods for LLMs"]
    ec = st.columns(2)
    for i, q in enumerate(examples):
        ec[i % 2].button(q, key=f"ex{i}", width="stretch", on_click=lambda q=q: ss.update(question=q))
    st.caption("Click one, then open the **AI Research** tab.")

# ================================================================== PAPERS
with t_papers:
    left, right = st.columns(2)
    with left:
        st.subheader("Discover papers")
        with st.form("discover_form"):
            q = st.text_input("Search query", placeholder="e.g. AI in healthcare diagnosis")
            a, b = st.columns([2, 1])
            srcs = a.multiselect("Sources", list(SOURCE_NAMES), default=list(SOURCE_NAMES),
                                 format_func=SOURCE_NAMES.get)
            n = b.selectbox("Per source", [5, 8, 12], index=1)
            if st.form_submit_button("Discover", type="primary") and q.strip() and srcs:
                found, errs = safe(discover, q.strip(), srcs, n, spinner="Searching…") or ([], [])
                added = ws.add_many(found)
                st.success(f"Found {len(found)} papers · {len(added)} new added")
                for e in errs:
                    st.warning(e)
                all_papers = ws.list()
    with right:
        st.subheader("Upload your papers")
        st.caption("PDF, TXT or Markdown — research papers, technical docs, industry reports.")
        files = st.file_uploader("Drop files here", type=["pdf", "txt", "md"], accept_multiple_files=True)
        for f in files or []:
            sig = (f.name, f.size)
            if sig in ss.seen_uploads:
                continue
            ss.seen_uploads.add(sig)
            try:
                paper = parse_upload(f.name, f.getvalue())
                if ws.add_many([paper]):
                    st.success(f"Added “{f.name}”")
                else:
                    st.info(f"“{f.name}” is already added")
            except Exception as e:
                st.error(f"{f.name}: {e}")
        all_papers = ws.list()

    st.divider()
    h1, h2, h3 = st.columns([3, 2, 1])
    h1.subheader(f"Library ({len(all_papers)})")
    flt = h2.text_input("Filter", placeholder="Filter…", label_visibility="collapsed")
    if h3.button("Clear all", width="stretch", disabled=not all_papers):
        ws.clear()
        st.rerun()
    shown = [p for p in all_papers if not flt or flt.lower() in (p["title"] + " " + p.get("abstract", "")).lower()]
    if not shown:
        st.info("Your library is empty — discover papers or upload documents above.")

    selected = []
    for p in shown[:60]:
        pid = p["id"]
        with st.container(border=True):
            c1, c2 = st.columns([0.04, 0.96])
            if c1.checkbox("select", key=f"sel_{pid}", label_visibility="collapsed"):
                selected.append(pid)
            authors = ", ".join(p.get("authors", [])[:4]) + (" et al." if len(p.get("authors", [])) > 4 else "")
            c2.markdown(f"**[{p['title']}]({p['url']})**" if p.get("url") else f"**{p['title']}**")
            meta = [f'<span class="src-{p.get("source")}">● {p.get("source")}</span>']
            meta += [x for x in (authors, str(p.get("year") or ""),
                                 p.get("venue") if p.get("source") != "arXiv" else "") if x and x != "—"]
            if p.get("citations") is not None:
                meta.append(f"★ {p['citations']:,} citations")
            if p.get("full_text"):
                meta.append("📄 full text")
            c2.markdown(" · ".join(meta), unsafe_allow_html=True)
            with c2.expander("Abstract"):
                st.write(p.get("abstract") or "No abstract available.")
            b = c2.columns([1.3, 1.3, 1.3, 1, 3])
            b[0].button("Key findings", key=f"sum_{pid}", on_click=toggle, args=(f"sum_{pid}",))
            b[1].button("Similar papers", key=f"sim_{pid}", on_click=toggle, args=(f"sim_{pid}",))
            if p.get("pdf_url") and not p.get("full_text") and b[2].button("Fetch full text", key=f"ft_{pid}"):
                words = safe(services.load_full_text, ws, pid, spinner="Downloading PDF…")
                if words:
                    st.success(f"Loaded {words:,} words of full text")
            if b[3].button("Remove", key=f"rm_{pid}"):
                ws.remove(pid)
                st.rerun()
            if ss.open_panels.get(f"sum_{pid}"):
                s = p.get("summary")
                if not s and not need_key():
                    s = safe(agents.summarize_paper, p, spinner="Extracting key findings…")
                    if s:
                        ws.update(pid, summary=s)
                if s:
                    c2.markdown(f"**TL;DR:** {s.get('tldr', '')}  \n**Problem:** {s.get('problem', '')}  \n"
                                f"**Method:** {s.get('method', '')}  \n**Results:** {s.get('results', '')}  \n"
                                f"**Limitations:** {s.get('limitations', '')}")
            if ss.open_panels.get(f"sim_{pid}"):
                sims = safe(ws.similar, pid, 4, spinner="Finding similar papers…") or []
                c2.markdown("**Most similar papers**\n" + "\n".join(
                    f"- {h['paper']['title']} · *similarity {h['score']}*" for h in sims))
    if len(shown) > 60:
        st.caption(f"Showing 60 of {len(shown)} papers — use the filter to narrow down.")

    if len(selected) >= 2:
        if st.button(f"Compare selected papers ({len(selected)})", type="primary") and not need_key():
            r = safe(agents.compare_papers, [ws.get(i) for i in selected[:6]], spinner="Comparing methodologies…")
            if r:
                st.subheader("Paper comparison")
                labels = {f"P{i}": ws.get(pid)["title"] for i, pid in enumerate(selected[:6], 1)}
                rows = r.get("rows", [])
                for row in rows:
                    row["paper"] = f"{row.get('paper')} — {labels.get(row.get('paper'), '')[:60]}"
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
                a, b = st.columns(2)
                a.markdown("**Similarities**\n" + "\n".join(f"- {x}" for x in r.get("similarities", [])))
                b.markdown("**Differences**\n" + "\n".join(f"- {x}" for x in r.get("differences", [])))
                if r.get("verdict"):
                    st.info(r["verdict"])
    elif shown:
        st.caption("Tick 2 or more papers to compare them side by side.")

# ================================================================== ASK & VERIFY
with t_ask:
    mode = st.segmented_control("Mode", ["💬 Ask the papers", "✅ Verify a claim", "🔎 Semantic search"],
                                default="💬 Ask the papers", label_visibility="collapsed")
    if not all_papers:
        st.info("Add papers in the **Papers** tab first.")

    elif mode == "💬 Ask the papers":
        st.caption("Answers come only from your papers, with [P#] citations (RAG).")
        scope = st.multiselect("Limit to specific papers (optional)", [p["id"] for p in all_papers],
                               format_func=lambda i: paper_label(ws.get(i)))
        for m in ss.qa_history:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
                if m.get("sources"):
                    with st.expander("Sources"):
                        sources_list(m["sources"])
        if st.button("Clear conversation", disabled=not ss.qa_history):
            ss.qa_history = []
            st.rerun()
        question = st.chat_input("Ask a question about your papers…")
        if question and not need_key():
            hist = [{"role": m["role"], "content": m["content"]} for m in ss.qa_history[-6:]]
            r = safe(services.ask, ws, question, scope or None, hist, spinner="Searching papers and answering…")
            if r:
                ss.qa_history += [{"role": "user", "content": question},
                                  {"role": "assistant", "content": cite_md(r["answer"], r["sources"]),
                                   "sources": r["sources"]}]
                st.rerun()

    elif mode == "✅ Verify a claim":
        st.caption("Check a statement against the literature: supported, contradicted, or not enough evidence.")
        with st.form("verify_form"):
            claim = st.text_area("Claim", placeholder="e.g. SHAP explanations are unstable for correlated features",
                                 height=80)
            auto = st.checkbox("Also search for new papers on this claim", value=False)
            go = st.form_submit_button("Verify claim", type="primary")
        if go and claim.strip() and not need_key():
            r = safe(services.verify, ws, claim.strip(), auto, spinner="Gathering and checking evidence…")
            if r:
                v = r["verdict"]
                st.markdown(f'<span class="rp-badge b-{v}" style="font-size:15px">{v.replace("_", " ").title()}</span>',
                            unsafe_allow_html=True)
                st.progress(r["confidence"], text=f"Confidence {r['confidence']:.0%}")
                st.markdown(cite_md(r["summary"], r["sources"]))
                for e in r.get("evidence", []):
                    st.markdown(f'<span class="rp-badge b-{e.get("stance")}">{e.get("stance")}</span> '
                                f'**{e.get("paper")}** — “{e.get("quote")}”', unsafe_allow_html=True)
                with st.expander("Papers checked"):
                    sources_list(r["sources"])

    else:
        st.caption(f"Meaning-based search, no LLM needed · engine: {ws.retrieval_mode()}")
        q = st.text_input("Search passages", placeholder="e.g. how do we evaluate explanation faithfulness?")
        if q:
            hits = safe(ws.search_chunks, q, 10, spinner="Searching (first run loads the SciBERT model)…") or []
            for h in hits:
                with st.container(border=True):
                    score = f"score {h['score']:.3f}" + (f" · semantic {h['dense']:.2f} · keyword {h['lexical']:.2f}"
                                                         if h["dense"] is not None else "")
                    st.markdown(f"**{h['paper']['title']}**  \n<small>{score}</small>", unsafe_allow_html=True)
                    st.write(h["chunk"][:600] + ("…" if len(h["chunk"]) > 600 else ""))

# ================================================================== PDF ASSISTANT
with t_pdf:
    st.subheader("Smart PDF Assistant")
    st.caption("Pick one document and chat with it. Upload PDFs in the **Papers** tab, or use “Fetch full text” "
               "on a discovered paper.")
    if not all_papers:
        st.info("Add or upload a paper first.")
    else:
        order = sorted(all_papers, key=lambda p: (not p.get("full_text"), p["title"]))
        pid = st.selectbox("Document", [p["id"] for p in order],
                           format_func=lambda i: ("📄 " if ws.get(i).get("full_text") else "📝 ") + paper_label(ws.get(i)))
        paper = ws.get(pid)
        if not paper.get("full_text"):
            cA, cB = st.columns([3, 1])
            cA.info("Only the abstract is available for this paper — answers will be limited.")
            if paper.get("pdf_url") and cB.button("Fetch full text", key="pdf_ft"):
                if safe(services.load_full_text, ws, pid, spinner="Downloading PDF…"):
                    st.rerun()
        else:
            st.caption(f"Full text loaded · {len(paper['full_text'].split()):,} words")

        hist = ss.pdf_history.setdefault(pid, [])
        quick = {"Summarise": "Summarise this paper in 6 bullet points.",
                 "Methodology": "Explain the methodology step by step.",
                 "Key results": "What are the key results and numbers reported?",
                 "Limitations": "What are the limitations and threats to validity?",
                 "Explain simply": "Explain this paper simply, as if to a first-year student.",
                 "Future work": "What future work or open questions does this paper suggest?"}
        qcols = st.columns(len(quick))
        asked = None
        for col, (label, prompt) in zip(qcols, quick.items()):
            if col.button(label, key=f"q_{label}", width="stretch"):
                asked = prompt
        for m in hist:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
                if m.get("excerpts"):
                    with st.expander("Excerpts used"):
                        for e in m["excerpts"]:
                            st.markdown(f"**{e['label']}** — {e['text'][:400]}…")
        typed = st.chat_input("Ask anything about this document…", key="pdf_chat")
        asked = typed or asked
        if asked and not need_key():
            h = [{"role": m["role"], "content": m["content"]} for m in hist[-6:]]
            r = safe(services.pdf_chat, ws, pid, asked, h, spinner="Reading the document…")
            if r:
                hist += [{"role": "user", "content": asked},
                         {"role": "assistant", "content": r["answer"], "excerpts": r["excerpts"]}]
                st.rerun()
        if hist and st.button("Clear chat", key="pdf_clear"):
            ss.pdf_history[pid] = []
            st.rerun()

# ================================================================== AI RESEARCH
with t_research:
    st.subheader("Ask your research assistant")
    st.caption("Runs the LangGraph multi-agent workflow: plan → retrieve → analyse → find gaps → verify → report.")
    st.text_area("Research question", key="question", height=100, label_visibility="collapsed")
    o1, o2 = st.columns([3, 1])
    auto = o1.checkbox("Auto-discover new papers (arXiv, Semantic Scholar, OpenAlex)", value=True,
                       help="Untick to analyse only papers already in your library, e.g. your uploads.")
    depth = o2.selectbox("Papers to analyse", [6, 8, 10], index=1)
    run = st.button("Run research workflow  →", type="primary", width="stretch")

    st.markdown("#### Agent workflow")
    step_ph = {k: st.empty() for k, _, _ in AGENTS}
    names = {k: (n, t) for k, n, t in AGENTS}

    def show_step(k, status="pending", detail="", elapsed=None):
        icon = {"pending": "⚪", "running": "🟣", "done": "✅", "error": "❌"}[status]
        n, t = names[k]
        right = f" &nbsp;`{elapsed}s`" if elapsed is not None else ""
        step_ph[k].markdown(f'<div class="rp-step">{icon} &nbsp;{n} – {t.lower()}{right}'
                            f'{f"<small>{detail}</small>" if detail else ""}</div>', unsafe_allow_html=True)

    last = ss.get("last_run")
    for k, _, _ in AGENTS:
        s_ = (last or {}).get("steps", {}).get(k, {})
        show_step(k, s_.get("status", "pending"), s_.get("detail", ""), s_.get("elapsed"))

    if run and not need_key() and len(ss.question.strip()) >= 5:
        result = {"question": ss.question, "steps": {}, "data": {}}
        for k, _, _ in AGENTS:
            show_step(k)
        with st.spinner("Agents at work… (first run may download the SciBERT model)"):
            for ev in run_research(ws, ss.question.strip(), auto, depth):
                if ev["type"] == "step":
                    result["steps"][ev["agent"]] = ev
                    show_step(ev["agent"], ev["status"], ev.get("detail", ""), ev.get("elapsed"))
                    if ev.get("data") is not None:
                        result["data"][ev["agent"]] = ev["data"]
                elif ev["type"] == "done":
                    result.update(report=ev["report"], papers=ev["papers"], elapsed=ev["elapsed"], state=ev["state"])
                elif ev["type"] == "error":
                    result["error"] = ev["message"]
        ss.last_run = result
        ss.pop("proposal", None)
        st.rerun()

    last = ss.get("last_run")
    if last:
        if last.get("error"):
            st.error(last["error"])
        d = last["data"]
        refs = last.get("papers") or d.get("retrieval", {}).get("papers", [])
        if "elapsed" in last:
            st.success(f"Completed in {last['elapsed']}s")

        if "planner" in d:
            with st.expander("🗺️ Research plan"):
                pl = d["planner"]
                if pl.get("scope"):
                    st.caption(pl["scope"])
                a, b = st.columns(2)
                a.markdown("**Sub-questions**\n" + "\n".join(f"{i}. {q}" for i, q in enumerate(pl["sub_questions"], 1)))
                b.markdown("**Search queries:** " + ", ".join(f"`{q}`" for q in pl["search_queries"]))
                b.markdown("**Key terms:** " + ", ".join(f"`{q}`" for q in pl.get("keywords", [])))
        if "retrieval" in d:
            with st.expander(f"📚 Retrieved evidence ({len(d['retrieval']['papers'])} papers)"):
                sources_list(d["retrieval"]["papers"])
                for w in d["retrieval"].get("warnings", []):
                    st.caption(f"⚠️ {w}")
        if "analysis" in d:
            with st.expander("🔬 Comparative analysis"):
                an = d["analysis"]
                for t in an.get("themes", []):
                    tail = cite_md("[" + ", ".join(t["papers"]) + "]", refs) if t.get("papers") else ""
                    st.markdown(f"**{t.get('name')}** — {cite_md(t.get('description', ''), refs)} {tail}")
                if an.get("methodology_comparison"):
                    st.dataframe(pd.DataFrame(an["methodology_comparison"]), width="stretch", hide_index=True)
                a, b = st.columns(2)
                a.markdown("**Consensus**\n" + "\n".join(f"- {cite_md(x, refs)}" for x in an.get("consensus", [])))
                b.markdown("**Contradictions**\n" + "\n".join(f"- {cite_md(x, refs)}" for x in an.get("contradictions", [])))
        if "gaps" in d:
            ev = d.get("evidence", {})
            with st.expander("🧩 Research gaps", expanded=True):
                if ev:
                    st.progress(ev.get("overall_confidence", 0.5),
                                text=f"Evidence confidence: {ev.get('overall_confidence', 0.5):.0%}")
                cols = st.columns(2)
                for i, g in enumerate(d["gaps"].get("gaps", [])):
                    chk = next((c for c in ev.get("checks", [])
                                if (c.get("gap_title") or "").lower() == (g.get("title") or "").lower()), None)
                    badges = f'<span class="rp-badge b-{g.get("novelty")}">{g.get("novelty")} novelty</span>'
                    if chk:
                        badges += (f'<span class="rp-badge b-{chk.get("verdict")}">'
                                   f'{(chk.get("verdict") or "").replace("_", " ")}</span>')
                    with cols[i % 2].container(border=True):
                        st.markdown(f"**{g.get('title')}**  \n{badges}", unsafe_allow_html=True)
                        st.markdown(cite_md(g.get("description", "") + " [" + ", ".join(g.get("evidence", [])) + "]", refs))
                        if g.get("why_it_matters"):
                            st.caption(f"Why it matters: {g['why_it_matters']}")
                        if g.get("suggested_direction"):
                            st.markdown(f"→ *{g['suggested_direction']}*")
        if last.get("report"):
            st.markdown("### 📄 Research report")
            with st.container(border=True):
                st.markdown(cite_md(last["report"], refs))
            st.download_button("Download report (.md)", last["report"], file_name="researchpilot-report.md")

        gaps_list = (last.get("state") or {}).get("gaps", {}) or {}
        if gaps_list.get("gaps"):
            st.markdown("### 📝 Research proposal generator")
            st.caption("Turn one of the evidence-backed gaps into a full research proposal.")
            gi = st.selectbox("Choose a research gap", range(len(gaps_list["gaps"])),
                              format_func=lambda i: gaps_list["gaps"][i].get("title", f"Gap {i + 1}"))
            if st.button("Generate proposal", type="primary") and not need_key():
                ss.proposal = safe(services.proposal, last["state"], gi, refs, spinner="Drafting proposal…")
            if ss.get("proposal"):
                with st.container(border=True):
                    st.markdown(cite_md(ss.proposal, refs))
                st.download_button("Download proposal (.md)", ss.proposal, file_name="research-proposal.md")

# ================================================================== LITERATURE REVIEW
with t_review:
    st.subheader("Literature review generator")
    st.caption("Synthesises papers by theme (not one-by-one summaries), with a comparison table and cited references.")
    with st.form("review_form"):
        topic = st.text_input("Topic", placeholder="e.g. Explainable AI for medical imaging")
        chosen = st.multiselect("Use specific papers (optional — otherwise the most relevant are picked)",
                                [p["id"] for p in all_papers], format_func=lambda i: paper_label(ws.get(i)))
        a, b, c = st.columns(3)
        k = a.slider("Number of papers", 5, 15, 10)
        style = b.selectbox("Style", ["academic", "concise survey", "beginner-friendly"])
        auto_r = c.checkbox("Discover new papers first", value=not all_papers)
        go = st.form_submit_button("Generate literature review", type="primary")
    if go and topic.strip() and not need_key():
        r = safe(services.literature_review, ws, topic.strip(), chosen or None, auto_r, k, style,
                 spinner="Reading papers and writing the review…")
        if r:
            ss.review_result = r
            for w in r.get("warnings", []):
                st.caption(f"⚠️ {w}")
    if ss.get("review_result", {}).get("review"):
        r = ss.review_result
        with st.container(border=True):
            st.markdown(cite_md(r["review"], r["sources"]))
        st.download_button("Download review (.md)", r["review"], file_name="literature-review.md")

# ================================================================== INSIGHTS & ML
with t_ins:
    ins = ws.insights()
    c = st.columns(4)
    c[0].metric("Papers", ins["total_papers"])
    yrs = list(ins["years"].keys())
    c[1].metric("Year span", f"{yrs[0]}–{yrs[-1]}" if yrs else "—")
    c[2].metric("Sources", len(ins["sources"]),
                help=" · ".join(f"{k}: {v}" for k, v in ins["sources"].items()) or None)
    c[3].metric("Research runs", ins["runs"])

    if ins["total_papers"] < 4:
        st.info("Add at least four papers to see topics and insights.")
    else:
        mla = safe(ws.ml_analysis, spinner="Running ML analysis…") or {}
        tp = mla.get("topics", {})
        st.subheader("🧪 Research topics (unsupervised ML)")
        if tp.get("topics"):
            st.caption(f"{tp['method']} · k = {tp['k']} chosen by silhouette score ({tp['silhouette']})")
            cols = st.columns(min(3, len(tp["topics"])))
            for i, t in enumerate(tp["topics"]):
                with cols[i % len(cols)].container(border=True):
                    st.markdown(f"**{t['label']}**  \n<small>{t['size']} papers · {', '.join(t['terms'][:6])}</small>",
                                unsafe_allow_html=True)
                    for pid_ in t["paper_ids"][:4]:
                        st.caption(f"• {ws.get(pid_)['title'][:80]}")

        clf = mla.get("classifier", {})
        st.subheader("🏷️ Topic classifier (supervised ML)")
        if clf.get("trained"):
            st.caption(f"TF-IDF + Logistic Regression trained on {clf['n_train']} labelled papers · "
                       f"cross-validated accuracy {clf['cv_accuracy']:.0%}" if clf.get("cv_accuracy") is not None
                       else f"Trained on {clf['n_train']} labelled papers")
            rows = [{"Paper": ws.get(pid_)["title"][:80], "Source": ws.get(pid_).get("source"),
                     "Predicted topic": v["predicted"], "Confidence": v["confidence"],
                     "Known label": v["true"] or "—"} for pid_, v in clf["predictions"].items() if ws.get(pid_)]
            rows.sort(key=lambda r: r["Known label"] != "—")  # unlabelled papers (e.g. uploads) first
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True, height=300, column_config={
                "Confidence": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")})
        else:
            st.caption(clf.get("reason", ""))

        a, b = st.columns(2)
        with a:
            st.subheader("Knowledge map")
            st.caption("Concepts linked when they appear in the same paper.")
            nodes, edges = ins["graph"]["nodes"], ins["graph"]["edges"]
            maxw = max([n["weight"] for n in nodes] or [1])
            dot = ['graph G { layout=neato; overlap=false; splines=true; bgcolor="transparent";',
                   'node [shape=circle, style=filled, fillcolor="#8b5cf6", color="#c4b5fd", fontcolor="#e8eaf2", '
                   'fontname="Helvetica", fontsize=10, label=""];', 'edge [color="#3b4470"];']
            for n_ in nodes:
                dot.append(f'"{n_["id"]}" [width={0.15 + 0.35 * n_["weight"] / maxw:.2f}, xlabel="{n_["id"]}"];')
            for e in edges[:45]:
                dot.append(f'"{e["source"]}" -- "{e["target"]}" [penwidth={min(e["weight"], 4)}];')
            st.graphviz_chart("\n".join(dot + ["}"]), width="stretch")
        with b:
            st.subheader("Top concepts")
            kw = pd.DataFrame(ins["keywords"][:14])
            if not kw.empty:
                st.dataframe(kw, hide_index=True, width="stretch", height=520, column_config={
                    "term": st.column_config.TextColumn("Concept"),
                    "score": st.column_config.ProgressColumn("Weight", min_value=0,
                                                             max_value=float(kw["score"].max()), format="%.2f")})
        a, b = st.columns(2)
        with a:
            st.subheader("Publications by year")
            if ins["years"]:
                st.bar_chart(pd.Series(ins["years"], name="papers"), color="#a855f7")
        with b:
            st.subheader("Most cited in workspace")
            for i, p in enumerate(ins["top_cited"], 1):
                st.markdown(f"{i}. [{p['title']}]({p.get('url') or '#'})  \n"
                            f"<small>{p['citations']:,} citations · {p.get('year') or 'n.d.'}</small>",
                            unsafe_allow_html=True)
            if not ins["top_cited"]:
                st.caption("Citation counts come from Semantic Scholar and OpenAlex results.")

    st.subheader("Research recommendations")
    if st.button("Generate recommendations", type="primary", disabled=not ins["total_papers"]) and not need_key():
        r = safe(agents.recommendations, all_papers, [k_["term"] for k_ in ins["keywords"]], spinner="Thinking…")
        if r:
            ss.recs = r.get("recommendations", [])
    cols = st.columns(2)
    for i, rec in enumerate(ss.get("recs", [])):
        with cols[i % 2].container(border=True):
            st.markdown(f"**{rec.get('title')}** · *{rec.get('difficulty', '')} difficulty*")
            st.write(rec.get("rationale", ""))
            st.markdown(f"**First step:** {rec.get('first_step', '')}")

st.divider()
st.caption("ResearchPilot · AI Research Workspace · v2.0 · Groq + LangGraph + SciBERT + FAISS")
