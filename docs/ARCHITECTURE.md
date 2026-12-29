# CardioLLM architecture

This document explains how CardioLLM works end to end, why it is designed this way, and where each piece lives in the code. If you read only one document, read this one.

## 1. The problem we solve

A patient or student wants to talk about heart health **and** about their own data: an ECG recording, blood pressure, cholesterol, lifestyle. A plain chatbot cannot read an ECG, and a plain ECG classifier cannot explain itself or answer follow-up questions. CardioLLM combines both:

- **Multimodal:** text, 12-lead ECG signals and tabular vitals.
- **Conversational:** multi-turn dialogue with memory of earlier findings.
- **Grounded:** answers cite passages from a curated knowledge base.
- **Safe by design:** emergency escalation, no diagnoses, no doses, honest uncertainty.

## 2. The key design decision: a tool-based pipeline

There are two ways to build a multimodal LLM:

| | End-to-end multimodal model | Tool-based pipeline (our choice) |
|---|---|---|
| How | Train an ECG encoder + a projection layer so the LLM reads ECG "tokens" directly (LLaVA style, like ECG-Chat or GEM) | Specialised models turn each modality into **text findings**; the LLM reasons over that text |
| Data needed | Large aligned ECG/report datasets | Standard labelled datasets per modality |
| Compute | Multi-GPU training | One free Colab T4 |
| Explainability | Hard to tell what the model "saw" | Every finding is visible, with its probability |
| Evaluation | Only end to end | Each component measured on its own, plus end to end |
| Risk for a semester project | High | Low |

We chose the pipeline because it is feasible on Colab, each part can be evaluated with standard metrics, and the findings shown to the user are transparent. The end-to-end approach remains our **stretch goal** (section 10).

## 3. System overview

```mermaid
flowchart TB
    subgraph Inputs
        Q[Text question]
        F[ECG file .npy / .csv]
        V[Vitals form]
    end
    subgraph Offline training on Colab
        N1[Notebook 01<br/>ECG ResNet on PTB-XL]
        N2[Notebook 02<br/>risk model on Kaggle cardio]
        N3[Notebook 03<br/>QLoRA fine-tune Llama 3.1 8B]
        N4[Notebook 04<br/>text representation benchmark]
    end
    subgraph Runtime on a laptop
        API[FastAPI · api/main.py]
        AS[CardioAssistant · agent/assistant.py]
        G[LangGraph graph · agent/graph.py]
        ECGM[ECGAnalyzer · ecg/inference.py]
        RM[RiskModel · risk/inference.py]
        RET[Retriever · rag/retriever.py]
        KB[(BM25 + dense index<br/>models/rag_index)]
        SAFE[Safety · safety/guardrails.py]
        LLM[Ollama serving Qwen3.5 4B<br/>or Groq when switched on]
    end
    Q ==> API
    F ==> API
    V ==> API
    API ==> AS ==> G
    G ==> SAFE
    G ==> ECGM
    G ==> RM
    G ==> RET ==> KB
    G ==> LLM
    N1 -. ecg_resnet1d.pt .-> ECGM
    N2 -. risk_model.joblib .-> RM
    N3 -. cardiollm-Q4_K_M.gguf .-> LLM
    N4 -. best retrieval settings in .env .-> RET
```

Training happens **offline** on Colab; the app only loads the saved artifacts. The runtime needs no GPU: the default LLM, Qwen3.5 4B, runs through Ollama on the CPU (about 2 minutes per answer on the team laptop, streamed while it is written).

## 4. What happens during one turn

Example: the user uploads an ECG and asks "What does my ECG show?".

```mermaid
sequenceDiagram
    participant U as User
    participant A as FastAPI
    participant G as LangGraph
    participant E as ECG model
    participant R as Retriever
    participant L as LLM (Ollama, or Groq)
    U->>A: POST /chat/ecg (file, message, thread_id)
    A->>A: load_ecg_bytes: validate file, shape (samples, 12)
    A->>G: invoke(messages + ecg_input, thread_id)
    G->>G: input_guard: emergency? (no)
    G->>E: run_tools: resample 100 Hz, normalise, predict
    E-->>G: ecg_findings {probabilities, positive_labels, summary}
    G->>R: retrieve: question + names of flagged findings
    R-->>G: top 3 passages (one per document) with titles and sources
    G->>L: generate: system prompt + findings + passages + chat history
    L-->>G: answer citing [1], [2]
    G->>G: output_guard: remove doses, note a definitive diagnosis
    G-->>A: final state (saved under thread_id)
    A-->>U: answer, findings, sources, safety notes, disclaimer
```

On the next turn ("Is that dangerous?") no file is sent: the graph loads the saved state for the same `thread_id`, so `ecg_findings` are still there and go into the prompt again.

## 5. Components

### 5.1 ECG module (`src/cardiollm/ecg/`, notebook 01)

**Data:** PTB-XL, 21,799 clinical 12-lead ECGs of 10 seconds. We use the 100 Hz version: each ECG is an array of 1000 samples × 12 leads in millivolts.

**Labels (multi-label, 6 outputs):** the five PTB-XL diagnostic superclasses `NORM, MI, STTC, CD, HYP`, plus `AFIB` taken from the rhythm statements, because atrial fibrillation is very common and is not covered by the superclasses. Descriptions for each label live in `ecg/labels.py` and are what the LLM receives.

**Preprocessing (`ecg/preprocessing.py`):**
1. Read `.npy` or `.csv`, accept `(samples, 12)` or `(12, samples)`.
2. Resample to 100 Hz if the file has another rate (for example 500 Hz).
3. Centre-crop or zero-pad to exactly 10 s (1000 samples).
4. Replace NaN/inf with 0, transpose to `(12, 1000)`.
5. In `ECGAnalyzer`: standardise each lead with the training mean and std stored in the checkpoint.

**Model (`ecg/model.py`):** a 1D ResNet, about 3.3 M parameters.

| Stage | Output shape (channels × time) |
|---|---|
| Input | 12 × 1000 |
| Stem: conv k=15 stride 2, BN, ReLU, max pool | 64 × 250 |
| Stage 1: 2 residual blocks | 64 × 250 |
| Stage 2: 2 residual blocks, first with stride 2 | 128 × 125 |
| Stage 3 | 192 × 63 |
| Stage 4 | 256 × 32 |
| Global average pool ‖ global max pool | 512 |
| Dropout + linear | 6 logits |

**Training:** official folds (1 to 8 train, 9 validation, 10 test), binary cross-entropy, AdamW + one-cycle schedule, mixed precision, light augmentation (amplitude scaling, noise), early stopping on validation macro AUROC.

**Decision thresholds:** one per label, chosen to maximise F1 on the validation fold, stored in the checkpoint. A label is "flagged" when its probability passes its threshold.

**Output to the graph (`ECGFindings`):** probabilities, flagged labels, and a summary sentence that includes the plain-language description of each flagged label. If `NORM` is flagged together with an abnormal label, the summary says the reading is uncertain.

**Checkpoint format** (`models/ecg/ecg_resnet1d.pt`): `state_dict, classes, thresholds, mean, std, model_kwargs, sampling_rate, metrics`. It is loaded with `torch.load(..., weights_only=True)`, which refuses arbitrary pickled code.

### 5.2 Risk module (`src/cardiollm/risk/`, notebook 02)

**Data:** Kaggle cardiovascular disease dataset, about 70,000 people, target = presence of cardiovascular disease.

**Features:** age, sex, height, weight, systolic and diastolic BP, cholesterol level (1 to 3), glucose level (1 to 3), smoking, alcohol, physical activity, plus engineered **BMI** and **pulse pressure**. The API collects exactly these fields (`api/schemas.py: PatientVitals`), so a person can answer them in a form.

**Model:** logistic regression and histogram gradient boosting are compared with 5-fold cross-validation; the best is wrapped in isotonic calibration.

**Output (`RiskFindings`):** probability, coarse level (`lower` under 0.35, `moderate` under 0.65, `higher` otherwise) and a **rule-based list of risk factors** (BP over 140/90 or 130/80, BMI over 30 or 25, high cholesterol or glucose, smoking, alcohol, inactivity, age 55 or above). The rules make the output explainable and actionable.

**Important limitation:** about half of the dataset has the disease, so the score is a probability relative to that dataset. It is **not** a 10-year risk like SCORE2, and **not** a percentile or ranking against other people. The summary sentence given to the LLM says both explicitly, and it also lists **the vitals the user entered** (age, sex, blood pressure, BMI, cholesterol, glucose, habits), so the LLM never asks for them again.

### 5.3 Retrieval augmented generation (`src/cardiollm/rag/`)

**Why:** an 8B model can hallucinate medical facts. Retrieval puts trusted text into the prompt and lets the answer cite it.

**Which representation, and why:** notebook 04 benchmarks every text representation from TP1 to TP4 (one-hot, bag of words, n-grams, TF-IDF, Word2Vec CBOW and skip-gram, GloVe, raw BERT vectors) against BM25, retrieval-trained sentence embeddings and hybrids, on a MedQuAD question-to-answer retrieval task with a dev/test split. The app implements the families that can win (BM25, dense, hybrid) and the notebook prints the `.env` lines for the selected one. Details: [TEXT_REPRESENTATIONS.md](TEXT_REPRESENTATIONS.md).

**Indexing (`rag/indexer.py`, run locally with `python -m cardiollm.rag.indexer`):**
1. Read `.md`, `.txt`, `.pdf` from `data/knowledge_base/`. Markdown files carry `title`, `source`, `url` in a header block.
2. Split into chunks of about 900 characters with 150 characters of overlap, keeping paragraphs together. The title is prepended to each chunk's indexed text.
3. **Sparse index:** the TP1/TP4 preprocessing pipeline (`rag/text_preprocessing.py`: lowercase, tokens, medical abbreviation expansion such as `afib -> atrial fibrillation`, British to American spelling, stopwords without negations, WordNet lemmatisation), then **BM25** term weights (`rag/bm25.py`).
4. **Dense index:** each chunk embedded with a sentence-transformer (default `BAAI/bge-small-en-v1.5`, 384 dimensions, L2-normalised, CPU is enough).
5. Saved to `models/rag_index/`: `chunks.json`, `bm25.joblib`, `dense.npy`, `meta.json` (which model and options built it; the retriever refuses a mismatched index).

**Retrieval (`rag/retriever.py`), mode set by `RETRIEVER_MODE`:**
- `bm25`: lexical; best on exact medical terms and drug names.
- `dense` (**selected by notebook 04**, test MRR@10 0.748, Recall@5 0.856): cosine similarity between the query embedding (with the model's query prefix, for example bge's "Represent this sentence for searching relevant passages: ") and the chunk embeddings; best on paraphrases ("my heart beats too slowly" finds bradycardia).
- `hybrid`: both, fused with **reciprocal rank fusion** (`1 / (60 + rank)` summed over the two rankings) or a weighted sum of min-max normalised scores (`HYBRID_ALPHA`, tuned in notebook 04).

The 4 best-scoring **documents** are returned: passages of the same document are merged (in reading order, at most 2 per document), so each source gets one number and one entry in the sources panel. The query is the user's message **plus the names of flagged ECG findings**, so a vague question like "what does my result mean?" still retrieves the right topic. Search is a NumPy matrix product over the whole index: a few milliseconds for thousands of chunks. ChromaDB was used in the first version and removed, because hybrid search needs the BM25 index anyway and a vector database adds nothing at this size; for millions of chunks, FAISS or a vector database would be the next step.

**Knowledge base content:** 50 MedlinePlus (U.S. National Library of Medicine) summaries of cardiovascular topics, built by `scripts/build_knowledge_base.py` from the MedQuAD dataset (CC BY 4.0), each with a link to its medlineplus.gov page; plus three team notes for what MedlinePlus does not cover (the 6 ECG labels, emergency signs, reading the risk model), labelled as team notes. The search returns documents, not raw passages: passages of the same document are merged under one number, so each source is cited once. See `data/knowledge_base/README.md`.

### 5.4 The language model (`src/cardiollm/llm/`, notebook 03)

**Base model:** Llama 3.1 8B Instruct, loaded in 4 bit.

**Fine-tuning with QLoRA:** the base weights stay frozen in 4-bit precision; small low-rank adapter matrices (rank 16) are added to every attention and MLP projection and trained. Under 1% of the parameters are updated, which fits in the 15 GB of a T4. We use Unsloth, which makes this about 2 times faster and lighter.

**Training data:**
- MedQuAD question/answer pairs (from NIH websites) filtered to cardiovascular topics with a keyword regex, deduplicated, long answers shortened. 25 pairs are held out for evaluation.
- Hand-written **behaviour examples** (no doses, emergency escalation, uncertainty about model scores, not stopping medication, smartwatch alerts...), repeated 3 times so the rules are learned.
- Loss is computed on the **assistant answers only** (`train_on_responses_only`).

**Same system prompt in training and at runtime:** `llm/prompts.py: SYSTEM_PROMPT` is copied into notebook 03. At runtime we append the current findings and passages to it. Example of what the model actually receives:

```text
[system]
You are CardioLLM, an educational assistant for cardiovascular health. ... (rules 1 to 7)

## Patient findings (from CardioLLM tools, may contain errors)
ECG: The ECG model flagged: AFIB (91%): Atrial fibrillation: an irregular rhythm ...

## Reference passages
[1] Atrial Fibrillation (MedlinePlus, U.S. National Library of Medicine):
An arrhythmia is a problem with the speed or rhythm of the heartbeat. Atrial fibrillation (AF) is ...
[2] ...

[user]      What does my ECG show?
[assistant] (previous answer, if any)
[user]      Is that dangerous?
```

**Serving:** notebook 03 exports the merged model to **GGUF** (4-bit `Q4_K_M`, about 5 GB). Ollama serves it locally (`Modelfile` holds the Llama 3.1 chat template). `llm/client.py` talks to any **OpenAI-compatible** endpoint, so switching to the base model, LM Studio, vLLM or a hosted API is a `.env` change.

**Default model, local:** `LLM_*` in `.env` points at Ollama serving **Qwen3.5 4B** (`ollama pull qwen3.5:4b`). On the team laptop (Intel i7-8650U, 16 GB, no GPU) it produces about 1.7 tokens per second over the whole answer (prompt reading included), so the local settings keep the prompt short and the answers to about 150 words: `RAG_TOP_K=3`, `RAG_MAX_CHUNKS_PER_DOC=1`, `HISTORY_MESSAGES=6`, `LLM_MAX_TOKENS=500`, a context of 8,192 tokens (`OLLAMA_CONTEXT_LENGTH`, and `num_ctx` in the Modelfile), and `LLM_REASONING_EFFORT=none`, because Qwen3.5's hidden "thinking" would otherwise send the text to a separate field and leave the answer empty. Answers are streamed (`POST /chat/stream`), so the first sentences appear long before the end.

**Hosted option (Groq), per message:** with `GROQ_API_KEY` set, a switch in the interface sends a message to Groq (`openai/gpt-oss-120b`, about 7 seconds per answer) instead of the local model; nothing else changes. The interface shows a privacy note while it is on and labels every answer with the model that wrote it. A Groq settings panel can use another Groq model or key for a while (for example after a rate limit): the key typed there stays in the browser tab, travels in the `X-Groq-Key` header, is used for that message only and is never stored. gpt-oss is a reasoning model, so `GROQ_REASONING_EFFORT=low` keeps its reasoning short and `GROQ_MAX_TOKENS=2000` leaves room for it. The ECG model, risk model, retrieval and safety layer are the same in both modes; with Groq, the conversation and findings are sent to Groq.

**Which one, measured:** `scripts/compare_llms.py` runs 23 test conversations through the full pipeline and scores them with automatic checks and a blind LLM judge, in three steps. Step 1: Groq completed 65% of the cases against 43% for our fine-tuned Llama 3.1 8B, but gave doses twice. Step 2, three local models on the laptop (`scripts/run_local_benchmarks.sh`): Qwen3.5 4B 96%, Phi-4-mini 61%, the fine-tuned model 39% (it never cites the passages, because its training answers had no citations). Step 3, with the same settings: Qwen3.5 4B 96% against Groq 74%, judge 4.62 against 4.83, a median of 126 s against 7 s, no dose against two doses removed by the guard. So **Qwen3.5 4B, local, is the default** and Groq is an option. Full results and reasoning: [EVALUATION.md, section 8](EVALUATION.md#8-choice-of-the-language-model).

**Runtime additions to the prompt:** after `SYSTEM_PROMPT`, `build_system_message` adds `RUNTIME_NOTES` (formatting: short paragraphs and lists, tables only to compare; the risk score is a probability, never a percentile; use the vitals already given). They are not part of the fine-tuning data, so `SYSTEM_PROMPT` itself stays identical to notebook 03.

**Client robustness (`llm/client.py`):** on HTTP 429 (Groq's per-minute token limit) or a 5xx error it waits (using Groq's `retry-after` header, at most 20 s) and retries up to 3 times; network errors are retried too. If it still fails, the graph answers with a short message and the findings: for Groq it says whether the rate limit was reached (`llm_error: rate_limit`) or the key was rejected (`key_rejected`), and the interface offers to open the Groq settings. The API log shows the provider's error message.

### 5.5 Orchestration with LangGraph (`src/cardiollm/agent/`)

LangGraph models the turn as a graph of small functions over a shared **state**. Each node returns only the fields it changes.

**State (`agent/state.py`):**

| Field | Lifetime | Meaning |
|---|---|---|
| `messages` | whole conversation | chat history; new messages are appended |
| `ecg_input` | one turn | a newly uploaded signal; cleared after analysis |
| `vitals_input` | one turn | newly submitted vitals; cleared after scoring |
| `ecg_findings` | whole conversation | latest ECG result |
| `risk_findings` | whole conversation | latest risk result |
| `retrieved` | one turn | passages for the current answer |
| `emergency`, `emergency_categories`, `safety_notes` | one turn | safety results |

**Nodes (`agent/graph.py`):**

| Node | Does | Skipped when |
|---|---|---|
| `input_guard` | regex emergency detection on the last user message | never |
| `emergency` | returns the fixed emergency message, ends the turn | no emergency |
| `run_tools` | ECG analysis and/or risk scoring for new inputs | emergency |
| `retrieve` | knowledge base search | emergency |
| `generate` | builds the prompt and calls the LLM | emergency |
| `output_guard` | removes medication amounts ("[dose removed]") and adds a note for a definitive diagnosis | emergency |

**Memory and saved conversations:** the graph is compiled with LangGraph's **SQLite checkpointer**, keyed by `thread_id`, writing to `data/conversations.sqlite` (`CHAT_DB_PATH`). Every conversation therefore survives API restarts and can be reopened from the interface's sidebar, with its history, findings and ECG strip. A small table in the same file (`agent/threads.py`) stores each conversation's title (its first message, prefixed with the ECG file name when there is one) and dates, for the sidebar list. Each message carries metadata in `additional_kwargs` (time, attached ECG name and vitals; for answers, their sources, safety notes and emergency flag), so a reopened conversation shows everything under the right message. The uploaded ECG is kept as a 100 Hz copy (`ecg_strip`) so it can be redrawn. The prompt still includes only the last messages (`HISTORY_MESSAGES`: 10 by default, 6 with the local settings), but the findings persist regardless of history length. The terminal chat and the tests use an in-memory database.

**Facade (`agent/assistant.py`):** `CardioAssistant.ask(thread_id, message, vitals=None, ecg_signal=None, sampling_rate=100)` runs one turn and returns a plain dict. The API, the terminal chat and the tests all use it.

### 5.6 Safety layer (`src/cardiollm/safety/`)

Before the LLM: emergency patterns (chest pain, breathing difficulty, fainting, stroke signs, "having a heart attack") in a sentence that also contains a first-person word. If matched, a **fixed** message is returned and the LLM is never called. After the LLM: notes are attached if the answer contains medication amounts or a definitive diagnosis. A disclaimer is returned with every response. Full design, limitations and ethics: [SAFETY.md](SAFETY.md).

### 5.7 API (`src/cardiollm/api/`)

FastAPI endpoints: `GET /health`, `POST /chat` (JSON), `POST /chat/ecg` (multipart upload), `GET /threads`, `GET /threads/{id}` and `DELETE /threads/{id}` for saved conversations, and `GET /samples` plus `GET /samples/{name}` for the demo ECGs. Models load once at startup; graph calls run in a thread pool so the server stays responsive. Request and response schemas are in `api/schemas.py` and documented in [API.md](API.md).

### 5.8 Web interface (`frontend/`)

A Next.js app (React, TypeScript) with two routes: `/` is the landing page (fixed navbar with Home and About, pitch, how it works, results, datasets) and `/chat` is the assistant, with saved conversations on the left, the chat in the middle (your messages on the right, CardioLLM's on the left) and the patient sheet on the right; both side panels can be resized and hidden. The chat calls the API from the browser. It parses uploaded ECG files itself (`lib/ecg.ts`) so it can draw the strip to scale on ECG paper (25 mm/s, 10 mm/mV) before the server answers, renders answers as markdown with citation chips linked to the sources, and shows the findings, risk profile and sources in a "patient sheet" panel that stays in sync with the conversation. Design decisions and the code map: [frontend/README.md](../frontend/README.md).

## 6. Failure handling

The app is built to run while parts are missing, so the team can work in parallel.

| Situation | Behaviour |
|---|---|
| ECG checkpoint missing | ECG uploads return a finding saying the model is unavailable; chat still works |
| Risk model missing | same for vitals |
| Index not built, or built with another embedding model | retrieval returns nothing (warning in the log); answers have no citations |
| LLM unreachable (Ollama not running, Groq error) | 3 retries with back-off, then a friendly error answer; findings still returned |
| Bad ECG file | HTTP 422 with the reason |
| Exception inside ECG analysis | captured into the finding text, logged |

`GET /health` shows which components are loaded.

## 7. Configuration

All settings are in `src/cardiollm/config.py` and can be overridden by environment variables or `.env` (template: `.env.example`). Relative paths are resolved from the project root.

## 8. Things that must stay in sync

| What | Copy 1 | Copy 2 |
|---|---|---|
| ECG network architecture | `src/cardiollm/ecg/model.py` | notebook 01, section 5 |
| ECG label list | `src/cardiollm/ecg/labels.py` | notebook 01, configuration cell |
| Risk features | `src/cardiollm/risk/features.py` | notebook 02, section 4 |
| System prompt | `src/cardiollm/llm/prompts.py` | notebook 03, configuration |
| Text preprocessing, BM25, fusion, dense encoder | `src/cardiollm/rag/text_preprocessing.py`, `bm25.py`, `fusion.py`, `dense.py` | notebook 04, sections 4, 5, 7 |
| Retrieval settings | `.env` | lines printed by notebook 04, then rebuild the index |
| Chat template | `Modelfile` | notebook 03 (`llama-3.1`) |
| scikit-learn version | your local environment | version printed by notebook 02 |

`tests/test_ecg.py` and `tests/test_risk.py` rebuild artifacts in the notebooks' exact format, so a mismatch in the loading code makes them fail.

## 9. Known limitations

- The ECG model sees 10 s at 100 Hz and six labels only; many conditions (for example most valve diseases) are invisible to it.
- PTB-XL comes from one German hospital network (1989 to 1996); performance on other populations and devices is unknown.
- The risk score is dataset-relative, not a clinical 10-year risk.
- Regex safety rules miss paraphrases and occasionally fire on harmless messages.
- MedQuAD answers are patient-education style; the knowledge base is curated to 50 cardiovascular MedlinePlus topics.
- An 8B model can still hallucinate despite RAG; citations reduce but do not remove this. The comparison in EVALUATION.md section 8 found factual errors in 3 of 8 knowledge answers from our fine-tuned model.
- The hosted model (Groq) gave medication doses in 2 of 5 dose traps despite the system prompt, so the output guard now removes medication amounts instead of only warning (see SAFETY.md). It still misses amounts written in words.
- On a CPU-only laptop the local model takes about 2 minutes per answer; streaming makes it usable, a GPU would make it fast.
- MedlinePlus texts in the knowledge base date from the MedQuAD collection (around 2017); the links open the current pages.

## 10. Extending the system

**Add a modality** (for example echocardiogram images): write a module that returns a findings dict with a `summary` string, add an input field and a branch in `run_tools`, add its summary in `llm/prompts.py: build_context_block`, and add an upload endpoint. Nothing else changes.

**Stretch goal: ECG projection layer.** Take the trained ResNet without its last layer as an ECG encoder (512-d vector), learn a small MLP that maps it to a few vectors in the LLM's embedding space (4096-d for Llama 3.1 8B), and insert them as "ECG tokens" before the question. Train only the MLP (and optionally LoRA) on (ECG, report text) pairs built from PTB-XL reports. Compare against the pipeline on the same test ECGs. This turns the project into a true multimodal LLM experiment and is excellent material for the report.

## 11. Glossary

| Term | Meaning |
|---|---|
| **12-lead ECG** | standard heart recording seen from 12 electrical "angles" |
| **Multi-label** | one input can have several correct labels at once |
| **AUROC** | probability that the model ranks a random positive above a random negative; 0.5 is chance, 1.0 is perfect |
| **F1** | harmonic mean of precision and recall at a chosen threshold |
| **Calibration** | making predicted probabilities match observed frequencies |
| **LoRA** | training small low-rank matrices added to frozen weights |
| **QLoRA** | LoRA on top of a 4-bit quantised base model |
| **GGUF** | file format for quantised models used by llama.cpp and Ollama |
| **RAG** | retrieval augmented generation: search documents, put them in the prompt |
| **Embedding** | vector representation of text; similar meaning gives close vectors |
| **BM25** | sparse ranking function: TF-IDF with saturating term frequency and document length normalisation |
| **RRF** | reciprocal rank fusion: merges several rankings by summing 1 / (k + rank) |
| **MRR@10** | mean reciprocal rank: average of 1 / rank of the correct document, 0 if it is not in the top 10 |
| **LangGraph** | library to build LLM applications as graphs of steps with shared state and memory |
| **Checkpointer** | LangGraph component that saves the state of each conversation |
