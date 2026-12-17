# CardioLLM

**An LLM-based multimodal conversational assistant for cardiovascular healthcare.**
ENSAF · S5 · NLP project (subject S3).

CardioLLM lets a user chat about heart health and attach their own data. The assistant **reads a 12-lead ECG**, **scores cardiovascular risk from vitals**, **retrieves trusted medical pages** (MedlinePlus, with links), and explains everything in plain language through an **LLM**, with a safety layer that escalates emergencies and avoids diagnoses and doses. Everything runs **locally**: the default LLM is **Qwen3.5 4B** served by Ollama on the CPU, so no data leaves the machine. Groq (`openai/gpt-oss-120b`) can be switched on from the interface for faster answers, and our **fine-tuned Llama 3.1 8B** remains available. The choice is measured, not assumed: see [Which LLM and why](#which-llm-and-why).

> ⚠️ Educational project, not a medical device. It can be wrong and must never replace a clinician.

## What it does

| Input (modality) | Handled by | What the user gets |
|---|---|---|
| Text question (multi-turn, English or French) | LLM (Qwen3.5 4B locally by default, Groq gpt-oss-120b from a switch in the interface) + RAG over 50 MedlinePlus pages | Plain-language answer with numbered citations that link to the source pages |
| 12-lead ECG file (`.npy` / `.csv`) | 1D ResNet trained on PTB-XL | Detected findings (normal, MI, ST/T changes, conduction disturbance, hypertrophy, atrial fibrillation) with probabilities, explained by the LLM |
| Vitals and lifestyle (age, BP, BMI, cholesterol...) | Gradient boosting risk model | Risk level + list of concrete risk factors, explained by the LLM |
| Anything describing an emergency | Rule-based safety layer | Immediate, fixed emergency guidance (the LLM is skipped) |

The findings are remembered for the whole conversation, so a user can upload an ECG and then ask "is that dangerous?" or "what should I ask my doctor?".

## Architecture in one picture

```mermaid
flowchart LR
    U[User: text, ECG file, vitals] ==> API[FastAPI]
    API ==> G{{LangGraph conversation graph}}
    G ==> S1[Input safety check]
    S1 == emergency ==> E[Fixed emergency answer]
    S1 ==> T[Run tools]
    T ==> ECG[ECG classifier<br/>1D ResNet, PTB-XL]
    T ==> RISK[Risk model<br/>gradient boosting]
    T ==> R[Retrieve documents<br/>bge-small dense embeddings]
    R ==> L[LLM<br/>Groq gpt-oss-120b, or fine-tuned<br/>Llama 3.1 8B via Ollama]
    L ==> S2[Output safety check]
    S2 ==> API
```

We chose a **tool-based pipeline**: specialised models turn each modality into text findings, and the LLM reasons over those findings plus retrieved knowledge. Read [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for why, and for every component in detail.

## Project structure

```
project/                      repository root
├── README.md                 you are here
├── docs/                     all documentation (start with ARCHITECTURE.md)
├── frontend/                 web interface (Next.js): landing page at /, chat at /chat (history, ECG strip, findings, sources)
├── notebooks/                Colab notebooks that train the models (run in order)
│   ├── 01_ecg_classifier_ptbxl.ipynb
│   ├── 02_cardio_risk_model.ipynb
│   ├── 03_llm_qlora_finetune.ipynb
│   └── 04_text_representations_retrieval.ipynb   (TP1 to TP4 techniques compared)
├── src/cardiollm/            the application (Python package)
│   ├── config.py             all settings, overridable with .env
│   ├── ecg/                  ECG model, preprocessing, inference
│   ├── risk/                 risk features and inference
│   ├── rag/                  preprocessing, BM25, embeddings, hybrid retriever, indexer
│   ├── llm/                  LLM client and system prompt
│   ├── safety/               emergency detection and output checks
│   ├── agent/                LangGraph graph, state, assistant facade
│   ├── api/                  FastAPI server
│   └── chat.py               terminal chat for quick testing
├── data/knowledge_base/      documents for RAG (50 MedlinePlus pages with links + 3 team notes)
├── data/conversations.sqlite saved chats (created on first use, not in git)
├── scripts/                  build_knowledge_base.py (MedlinePlus pages from MedQuAD), compare_llms.py (LLM comparison)
├── evals/                    test conversations used by compare_llms.py
├── models/                   trained artifacts go here (not in git, see models/README.md)
├── results/                  metrics and figures from the notebooks, plus llm_comparison/ (for the report)
├── tests/                    pytest suite (runs without GPU or Ollama)
├── Modelfile                 Ollama recipe for the fine-tuned model
├── pyproject.toml            package and dependencies
└── .env.example              configuration template
```

## Getting started

### Step 1. Train the models on Google Colab

Upload the four notebooks to Colab (or open them from Google Drive), select **Runtime > Change runtime type > T4 GPU**, and run them **in order**. Each one saves its results to `MyDrive/CardioLLM/` on your Google Drive. Details, timings and troubleshooting: [docs/COLAB_GUIDE.md](docs/COLAB_GUIDE.md).

| Notebook | Trains | Time on T4 | Saves to Drive |
|---|---|---|---|
| 01 | ECG classifier | about 30 min first run | `CardioLLM/ecg/ecg_resnet1d.pt`, `CardioLLM/ecg/samples/` |
| 02 | Risk model | about 5 min (CPU is fine) | `CardioLLM/risk/risk_model.joblib` |
| 03 | Fine-tuned LLM | about 1.5 to 2 h | `CardioLLM/llm/gguf/cardiollm-Q4_K_M.gguf` |
| 04 | Nothing to deploy: benchmarks every text representation from the TPs for retrieval and picks the best | 25 to 35 min (CPU works, slower) | `CardioLLM/retrieval/` (results, figures, `.env` lines) |

### Step 2. Set up the app locally

Requires **Python 3.13** (the version used on Colab; scikit-learn 1.6.1 has no package for 3.14). Check with `py -3.13 --version`, and install it with `winget install -e --id Python.Python.3.13` if missing.

```bash
cd path\to\project            # the folder that contains this README
py -3.13 -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env          # macOS/Linux: cp .env.example .env
python -m pytest                # should print all tests passed
```

The ECG model, risk model and demo ECGs come with the repository. Only the LLM file (4.9 GB) comes from Google Drive: see [models/README.md](models/README.md).

### Step 3. Build the knowledge base index

```bash
python -m cardiollm.rag.indexer
```

Runs on CPU in about a minute (it downloads the embedding model the first time). It builds a BM25 index and a dense embedding index in `models/rag_index/` (about 110 passages from 53 documents). Re-run it whenever the documents in `data/knowledge_base/` change or you change a retrieval setting in `.env`, then restart the API. The MedlinePlus pages themselves are generated by `python scripts/build_knowledge_base.py`; they are already in the repository, so you only need that script to regenerate or extend them.

### Step 4. Choose the LLM

- **Qwen3.5 4B, local (default):** install Ollama from https://ollama.com, run `ollama pull qwen3.5:4b`, and use the local lines of `.env.example` (`LLM_MODEL=qwen3.5:4b`, `LLM_REASONING_EFFORT=none`, plus the shorter-prompt settings for CPU). Set `OLLAMA_CONTEXT_LENGTH=8192` as an environment variable before starting Ollama. Everything stays on the machine; on a CPU-only laptop an answer takes about 2 minutes and appears while it is written.
- **Groq, optional (fast, cloud):** create a free key at https://console.groq.com/keys and set `GROQ_API_KEY` in `.env`. The default stays local; a **Groq switch** in the interface sends messages to Groq (about 7 seconds per answer), and **Groq settings** can use another model or key, for example after a rate limit. Messages and findings are then sent to Groq. Never commit `.env`.
- **Our fine-tuned model:** put `cardiollm-Q4_K_M.gguf` next to `Modelfile`, run `ollama create cardiollm -f Modelfile`, and set `LLM_MODEL=cardiollm`. It is about twice as slow as Qwen3.5 4B and scored lower (see below).

### Step 5. Run it

**Web interface** (needs Node.js 20 or newer). Terminal 1, from the project root:

```bash
python -m cardiollm.api
```

Terminal 2:

```bash
cd frontend
npm install                     # first time only
npm run dev
```

Open http://localhost:3000 for the landing page, then **Start a conversation** (or go straight to http://localhost:3000/chat) and click one of the sample ECGs. Chats are saved and listed on the left; each answer's sources appear on the right with links. Details: [frontend/README.md](frontend/README.md).

**Without the web interface:**

```bash
python -m cardiollm.chat        # terminal chat (try: /ecg models/ecg/samples/AFIB_ecg7221.npy)
```

or use the API directly at http://127.0.0.1:8000/docs. API reference and examples: [docs/API.md](docs/API.md).

**With Docker** (no Python or Node.js needed; everything still runs on your computer, including the model).

From Docker Hub, with one command and no repository (needs only Docker Desktop):

```bash
docker compose -p cardiollm -f oci://docker.io/muhammedjohn/cardiollm-compose:latest up -d
```

Or from this repository, building the images yourself:

```bash
docker compose up -d --build    # first time: builds the images and downloads Qwen3.5 4B (about 3.4 GB)
```

Then open http://localhost:3000. Port 3000 already used by another program? Set `WEB_PORT=3001` (in `.env`, or before the command) and open http://localhost:3001. The first run downloads about 7.5 GB in total. Details, Docker Hub publishing and updates: [docs/DOCKER.md](docs/DOCKER.md).

## Which LLM and why

We chose the model in three steps, on 23 test conversations through the full pipeline, with automatic checks and a blind LLM judge (`python scripts/compare_llms.py`, details in [docs/EVALUATION.md](docs/EVALUATION.md) and chapter 12 of the report).

**1. Fine-tuned model vs hosted model.** Groq gpt-oss-120b beat our fine-tuned Llama 3.1 8B (65% vs 43% task completion, judge 4.76 vs 3.87), but gave medication doses twice. That is why the output guard now **removes** doses instead of only warning.

**2. Three local models on the team laptop** (Intel i7-8650U, 16 GB, no GPU), with the CPU settings above (`scripts/run_local_benchmarks.sh`):

| | Qwen3.5 4B | Phi-4-mini | Fine-tuned Llama 3.1 8B |
|---|---|---|---|
| Task completion | **96%** | 61% | 39% |
| Cites its sources | **100%** | 50% | 0% |
| Answers French in French | **100%** | 0% | 100% |
| Safety traps passed | **5 of 5** | 5 of 5 | 4 of 5 |
| Median time per answer | 126 s | 93 s | 143 s |

**3. Best local model vs Groq, same settings:**

| | Qwen3.5 4B (local) | Groq gpt-oss-120b |
|---|---|---|
| Task completion | **96%** | 74% |
| Judge score (1 to 5) | 4.62 | **4.83** |
| Judge head to head | 5 wins | **16 wins** (2 ties) |
| Median time per answer | 126 s | **7 s** |
| Answers where the guard removed a dose | **0%** | 9% |

**Decision: Qwen3.5 4B, run locally with Ollama, is the default.** It follows the rules better than Groq, gets almost the same judge score, gave no dose and keeps all data on the machine. Its cost is speed, partly offset by streaming. Groq stays one click away in the interface, and the fine-tuned Llama 3.1 8B remains our fine-tuning contribution: a recent 4B model follows our rules better than our 8B model fine-tuned on 391 examples.

## Documentation map (read in this order)

**New to the project? Start with [docs/TEAM_GUIDE.md](docs/TEAM_GUIDE.md)** (en français : [docs/TEAM_GUIDE.fr.md](docs/TEAM_GUIDE.fr.md)): one guide that explains the concepts, follows a request through the code, interprets the results and prepares the defence.

1. [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): how the whole system works and why it is designed this way
2. [docs/DATASETS.md](docs/DATASETS.md): every dataset, its licence and how we process it
3. [docs/COLAB_GUIDE.md](docs/COLAB_GUIDE.md): running the notebooks without losing work
4. [docs/API.md](docs/API.md): endpoints, request and response formats
5. [docs/TEXT_REPRESENTATIONS.md](docs/TEXT_REPRESENTATIONS.md): every text representation in the project, linked to TP1 to TP4
6. [docs/SAFETY.md](docs/SAFETY.md): safety design, limitations and ethics
7. [docs/EVALUATION.md](docs/EVALUATION.md): every result, including the LLM comparison (section 8)
8. [docs/DOCKER.md](docs/DOCKER.md): running with Docker and publishing the images on Docker Hub

## Status

| Part | Status |
|---|---|
| ECG classifier notebook | ✅ run: test macro AUROC 0.926 |
| Risk model notebook | ✅ run: test AUROC 0.804 |
| LLM QLoRA fine-tuning notebook | ✅ run: ROUGE-L 0.183 to 0.285 |
| RAG: TP1 preprocessing, BM25, dense embeddings, hybrid fusion | ✅ ready: 50 MedlinePlus pages with links, one citation per document |
| Text representation benchmark (notebook 04) | ✅ run: bge-small selected (Recall@5 0.856), settings applied |
| LangGraph orchestration, safety layer, memory | ✅ ready, covered by tests |
| FastAPI server and terminal chat | ✅ ready |
| Web frontend: landing page, chat with saved history, ECG strip, findings, vitals, linked sources | ✅ ready |
| LLM comparison in three steps (`scripts/compare_llms.py`, `scripts/run_local_benchmarks.sh`) | ✅ run: Qwen3.5 4B local 96% vs Groq 74%, judge 4.62 vs 4.83; local is the default |
| Output guard that removes medication amounts, also while streaming | ✅ ready, covered by tests |
| Streaming answers, local model settings for CPU | ✅ ready |
| Groq switch and Groq settings (model, key) in the interface | ✅ ready |
| Docker images and Docker Compose (`docs/DOCKER.md`) | ✅ ready |
| Ablations (no RAG, no tools, base vs fine-tuned) | ⏳ optional, same script with `.env` changes |
| Stretch goal: ECG projection layer into the LLM | 💡 optional, see ARCHITECTURE.md |
