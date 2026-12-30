# ResearchPilot

**An Intelligent Multi-Agent Research Intelligence Platform**

ResearchPilot helps students, researchers and professionals understand research papers, analyse existing work and find new research directions. It combines **Machine Learning + Deep Learning + NLP + RAG + Multi-Agent AI**, and the only API key it needs is **Groq**.

---

## Quick start

```bash
cd researchpilot
python -m venv .venv
.venv\Scripts\activate             # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt    # first install takes a few minutes (PyTorch)
streamlit run streamlit_app.py
```

The app opens at **http://localhost:8501**. Paste your Groq key in the **sidebar**, or put it in `.env` (same folder as `streamlit_app.py`).

> The first semantic search downloads the SciBERT-based SPECTER model (~440 MB) once. To skip deep learning on a slow machine, set `USE_EMBEDDINGS=false` in `.env`; the app then uses TF-IDF only.

## Features

| Tab | What it does |
|---|---|
| **Papers** | Collects papers from **arXiv, Semantic Scholar and OpenAlex**, plus PDF/TXT uploads. Each paper offers key-finding extraction, similar-paper search (embeddings), **Fetch full text** (open-access PDFs) and **side-by-side comparison**. |
| **Ask & Verify** | **RAG Q&A** with `[P#]` citations, **Evidence Verification** of any claim (supported / contradicted / insufficient), and **Semantic search** (no LLM). |
| **PDF Assistant** | **Smart PDF Assistant**: chat with one document, with quick actions (summary, methodology, results, limitations, explain simply, future work). |
| **AI Research** | A **LangGraph** multi-agent workflow that ends in a cited report, plus a **Research Proposal Generator** for any gap it finds. |
| **Literature Review** | Thematic **literature review** with a comparison table and references. |
| **Insights & ML** | **K-Means topic discovery**, a **Logistic Regression topic classifier**, a knowledge map, top concepts, papers by year, most-cited papers and recommendations. |

## How it works

```
Collect → Read → ML analysis → Deep learning → Semantic search → RAG Q&A → Gaps → Proposal
```

| Layer | Technology | Purpose |
|---|---|---|
| Language | Python | Everything |
| Machine learning | scikit-learn | K-Means topics (k picked by silhouette score), TF-IDF + Logistic Regression topic classifier (cross-validated) |
| Deep learning | PyTorch + Sentence Transformers + **SciBERT (SPECTER)** | Scientific text embeddings |
| Similarity search | **FAISS** | Vector index; hybrid score = 0.65 · semantic + 0.35 · TF-IDF |
| Multi-agent | **LangGraph** | Planner → Retrieval → Analysis → Gaps → Evidence → Report, with a refinement loop |
| LLM | **Groq** (`openai/gpt-oss-120b`, `gpt-oss-20b`) | Reasoning, writing, verification |
| Backend | FastAPI | REST API (`python run_api.py` → `/docs`) |
| UI | Streamlit | Web app |

### LangGraph workflow

```
START → Planner → Retrieval ─┬─ no papers → END
                             └→ Analysis → Gaps → Evidence ─┬─ confidence < 45% → Retrieval (refine once)
                                                            └→ Report → END
```

If the Evidence agent finds weak support, the graph loops back. It searches for papers on the gap topics, then re-analyses before writing the report.

### Why the answers can be trusted

* Retrieved passages are labelled `[P1]…[Pn]`, and every agent must cite them.
* The reference list is built from real paper metadata, never written by the LLM.
* A separate Evidence agent checks each gap against the excerpts.

## Project structure

```
researchpilot/
├── streamlit_app.py        Streamlit UI (main app)
├── run_api.py              optional FastAPI server
├── backend/app/
│   ├── graph.py            LangGraph multi-agent workflow
│   ├── agents.py           all LLM agents (planner, analysis, gaps, evidence, report, Q&A, PDF chat,
│   │                       verification, literature review, proposal, comparison, summaries)
│   ├── services.py         features shared by the UI and the API
│   ├── store.py            workspace, chunking, hybrid FAISS + TF-IDF retrieval
│   ├── embeddings.py       Sentence Transformers (SciBERT/SPECTER) + FAISS index + cache
│   ├── ml.py               K-Means topics, Logistic Regression classifier
│   ├── sources.py          arXiv, Semantic Scholar, OpenAlex, PDF parsing
│   ├── llm.py              Groq client: retries, model auto-fallback, JSON parsing
│   ├── main.py             FastAPI routes
│   └── config.py
├── .env                    your settings (Groq key goes here)
└── requirements.txt
```

## Troubleshooting

| Problem | Fix |
|---|---|
| `model ... does not exist` | Groq retired the Llama 3.x models. The app switches to an available model automatically; you can also set `GROQ_MODEL_MAIN=openai/gpt-oss-120b` in `.env`. |
| Rate-limit errors | The free tier has per-minute limits. The app waits and retries; you can also lower **Papers to analyse**. |
| Semantic Scholar warning (429) | Its free API is shared and often busy. arXiv and OpenAlex still work. |
| Slow first search | The SciBERT model is downloading (once). Or set `USE_EMBEDDINGS=false`. |
| Scanned PDF can't be read | It has no text layer (OCR isn't included). |
