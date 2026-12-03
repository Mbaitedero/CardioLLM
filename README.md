# CardioLLM

**An LLM-based multimodal conversational assistant for cardiovascular healthcare.**
ENSAF · S5 · NLP project (subject S3).

CardioLLM lets a user chat about heart health and attach their own data. The assistant **reads a 12-lead ECG**, **scores cardiovascular risk from vitals**, **retrieves trusted medical passages**, and explains everything in plain language through a **fine-tuned LLM**, with a safety layer that escalates emergencies and avoids diagnoses and doses.

> ⚠️ Educational project, not a medical device. It can be wrong and must never replace a clinician.

## What it does

| Input (modality) | Handled by | What the user gets |
|---|---|---|
| Text question (multi-turn) | Fine-tuned Llama 3.1 8B (QLoRA) + RAG | Plain-language answer with citations, follow-up questions |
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
    T ==> R[Retrieve passages<br/>hybrid BM25 + dense embeddings]
    R ==> L[Fine-tuned LLM<br/>Llama 3.1 8B QLoRA via Ollama]
    L ==> S2[Output safety check]
    S2 ==> API
```

We chose a **tool-based pipeline**: specialised models turn each modality into text findings, and the LLM reasons over those findings plus retrieved knowledge. Read [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for why, and for every component in detail.

## Project structure

```
project/                      repository root
├── README.md                 you are here
├── docs/                     all documentation (start with ARCHITECTURE.md)
├── frontend/                 web interface (Next.js): chat, ECG strip on ECG paper, findings, vitals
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
├── data/knowledge_base/      documents for RAG (seed notes, replace with official sources)
├── models/                   trained artifacts go here (not in git, see models/README.md)
├── results/                  metrics, evaluation answers and figures from the notebooks (for the report)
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

Runs on CPU in about a minute (it downloads the embedding model the first time). It builds a BM25 index and a dense embedding index in `models/rag_index/`. Re-run it whenever you add documents to `data/knowledge_base/` or change a retrieval setting in `.env` (for example after notebook 04).

### Step 4. Serve the LLM with Ollama

Install Ollama from https://ollama.com, then either:

- **Fine-tuned model** (after notebook 03): put `cardiollm-Q4_K_M.gguf` next to `Modelfile` and run `ollama create cardiollm -f Modelfile`. Keep `LLM_MODEL=cardiollm` in `.env`.
- **Base model** (to work before fine-tuning is done): `ollama pull llama3.1:8b` and set `LLM_MODEL=llama3.1:8b` in `.env`.
- **Groq, for speed** (answers in seconds instead of minutes on a CPU laptop): create a free key at https://console.groq.com/keys and use the Groq lines shown in `.env.example`. This uses a general hosted model (`openai/gpt-oss-20b` or `-120b`), not our fine-tuned one, and messages leave your machine. Ollama is then not needed.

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

Open http://localhost:3000 and click one of the sample ECGs. Details: [frontend/README.md](frontend/README.md).

**Without the web interface:**

```bash
python -m cardiollm.chat        # terminal chat (try: /ecg models/ecg/samples/AFIB_ecg7221.npy)
```

or use the API directly at http://127.0.0.1:8000/docs. API reference and examples: [docs/API.md](docs/API.md).

## Documentation map (read in this order)

**New to the project? Start with [docs/TEAM_GUIDE.md](docs/TEAM_GUIDE.md)** (en français : [docs/TEAM_GUIDE.fr.md](docs/TEAM_GUIDE.fr.md)): one guide that explains the concepts, follows a request through the code, interprets the results and prepares the defence.

1. [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): how the whole system works and why it is designed this way
2. [docs/DATASETS.md](docs/DATASETS.md): every dataset, its licence and how we process it
3. [docs/COLAB_GUIDE.md](docs/COLAB_GUIDE.md): running the notebooks without losing work
4. [docs/API.md](docs/API.md): endpoints, request and response formats
5. [docs/TEXT_REPRESENTATIONS.md](docs/TEXT_REPRESENTATIONS.md): every text representation in the project, linked to TP1 to TP4
6. [docs/SAFETY.md](docs/SAFETY.md): safety design, limitations and ethics
7. [docs/EVALUATION.md](docs/EVALUATION.md): metrics, ablations and the results table to fill in

## Status

| Part | Status |
|---|---|
| ECG classifier notebook | ✅ run: test macro AUROC 0.926 |
| Risk model notebook | ✅ run: test AUROC 0.804 |
| LLM QLoRA fine-tuning notebook | ✅ run: ROUGE-L 0.183 to 0.285 |
| RAG: TP1 preprocessing, BM25, dense embeddings, hybrid fusion | ✅ ready (seed knowledge base, to be extended with official sources) |
| Text representation benchmark (notebook 04) | ✅ run: bge-small selected (Recall@5 0.856), settings applied |
| LangGraph orchestration, safety layer, memory | ✅ ready, covered by tests |
| FastAPI server and terminal chat | ✅ ready |
| Web frontend (Next.js: chat, ECG strip, findings, vitals, sources) | ✅ ready |
| End-to-end evaluation script and ablations | ⏳ after the models are trained |
| Stretch goal: ECG projection layer into the LLM | 💡 optional, see ARCHITECTURE.md |
