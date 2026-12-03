# CardioLLM team guide

*Version française : [TEAM_GUIDE.fr.md](TEAM_GUIDE.fr.md)*

This guide is written for every member of the team, whatever part of the project you worked on. After reading it you should be able to explain any part of CardioLLM, run it, change it, and answer the jury's questions. It assumes you know Python and the NLP course (TP1 to TP4), nothing more. Reading time: about 90 minutes.

The other documents go deeper on one topic each; this guide links to them when useful.

---

## Part 1. The project in one page

**The subject (S3):** "CardioLLM: LLM-based multimodal conversational assistant for cardiovascular healthcare."

**What we built:** a chat assistant that a patient or a student can talk to about heart health, and to which they can give their own data:

| The user gives | CardioLLM does |
|---|---|
| A question in text (English or French) | answers in plain language, citing MedlinePlus pages you can open |
| A 12-lead ECG file | detects 6 findings (normal, heart attack pattern, ST/T changes, conduction disturbance, hypertrophy, atrial fibrillation) and explains them |
| Their vitals (age, blood pressure, weight, cholesterol, smoking...) | estimates a cardiovascular risk level and lists the concrete risk factors |
| A message describing an emergency | immediately tells them to call emergency services, without waiting for the LLM |

It remembers the conversation: after uploading an ECG you can ask "is that dangerous?" and it still knows what the ECG showed.

**A demo in four steps** (what the jury will see):
1. Open the landing page, click **Start a conversation**, then click the sample ECG "Atrial fibrillation". The ECG is drawn on pink ECG paper in the patient sheet.
2. Send. CardioLLM flags atrial fibrillation (91% in the patient sheet) and explains what it is, with numbered sources.
3. Ask "Is that dangerous?". It answers about stroke risk, still referring to the ECG.
4. Type "I have crushing chest pain right now". A red emergency message appears instantly.

**The numbers to remember:**

| Component | Result |
|---|---|
| ECG classifier | test macro AUROC **0.926** on PTB-XL (published strong models: about 0.93) |
| Risk model | test AUROC **0.804** |
| Fine-tuned LLM | ROUGE-L **0.183 to 0.285** after fine-tuning (+55%) |
| Retrieval | bge-small embeddings, Recall@5 **0.856** (best of 19 methods compared) |
| Choice of LLM | Groq gpt-oss-120b: **65%** task completion vs 43% for our fine-tuned model, judge **4.76** vs 3.87, 10 s vs 130 s per answer |
| Tests | 50 automated tests pass |

---

## Part 2. The big picture

### 2.1 The key design decision

A "multimodal LLM" can be built in two ways:

1. **End to end:** train an ECG encoder and connect it directly to the LLM's internal representation, so the LLM "sees" the ECG as special tokens (like LLaVA for images, or ECG-Chat). Very powerful, but it needs large paired datasets (ECG + written reports) and several GPUs.
2. **Tool-based pipeline:** specialised models read each modality and turn what they find into **text**; the LLM then reasons over that text, together with the conversation and retrieved documents.

We chose the **pipeline**. Reasons you should be able to give:
- It runs on a free Colab T4 GPU; the end-to-end approach does not.
- Each part is measured with its own standard metric (AUROC for the ECG, AUROC for risk, Recall for retrieval, ROUGE and a rubric for the LLM). With end to end, you only get one blurry overall score.
- It is explainable: the user sees exactly what the ECG model found and with which probability.
- It is modular: adding a new modality means adding one more "tool".

The end-to-end approach is described as our stretch goal in `docs/ARCHITECTURE.md`, section 10.

### 2.2 The architecture

```mermaid
flowchart LR
    U[User: text, ECG file, vitals] ==> FE[Web interface<br/>Next.js]
    FE ==> API[FastAPI server]
    API ==> G{{LangGraph graph}}
    G ==> S1[Input safety check]
    S1 == emergency ==> E[Fixed emergency answer]
    S1 ==> T[Run tools]
    T ==> ECG[ECG classifier<br/>1D ResNet]
    T ==> RISK[Risk model<br/>gradient boosting]
    T ==> R[Retrieve passages<br/>bge-small embeddings]
    R ==> L[LLM<br/>fine-tuned Llama 3.1 8B or Groq]
    L ==> S2[Output safety check]
    S2 ==> API
```

Two phases:
- **Offline, on Colab:** four notebooks train the models and compare text representations. They save files (model weights, metrics) to Google Drive.
- **Online, on a laptop:** the app loads those files and answers in real time. No GPU is needed, except to run the LLM locally fast; with Groq the LLM runs in the cloud.

---

## Part 3. The concepts you need

Read the ones you are less sure about. Each one is explained as you would explain it to the jury.

### 3.1 The ECG

An electrocardiogram records the heart's electrical activity. A **12-lead** ECG looks at the heart from 12 electrical "angles": 6 limb leads (I, II, III, aVR, aVL, aVF) and 6 chest leads (V1 to V6). Our recordings last 10 seconds at 100 samples per second, so one ECG is a table of **1000 time steps × 12 leads**, in millivolts.

Each heartbeat makes a P wave (upper chambers contract), a QRS complex (lower chambers contract) and a T wave (recovery). The 6 findings we detect:

| Label | Plain meaning |
|---|---|
| NORM | normal ECG |
| MI | pattern of a current or past heart attack |
| STTC | changes in the ST segment or T wave (possible reduced blood flow, or other causes) |
| CD | conduction disturbance: the electrical signal takes an abnormal path (for example bundle branch block) |
| HYP | hypertrophy: voltage pattern of thickened heart walls |
| AFIB | atrial fibrillation: irregular rhythm, raises stroke risk |

The first five are the official PTB-XL "diagnostic superclasses". We added AFIB because rhythm problems are not covered by those five, and AFib is one of the most common things people ask about.

ECG paper, which the interface reproduces, is printed at **25 mm per second** horizontally and **10 mm per millivolt** vertically, on a grid of 1 mm squares with bolder 5 mm squares.

### 3.2 Multi-label classification, AUROC, thresholds

One ECG can have several findings at once (for example MI and CD), so this is **multi-label** classification: the model outputs 6 independent probabilities (one sigmoid per label), not one softmax over 6 classes.

**AUROC** (area under the ROC curve) measures how well the model ranks positives above negatives, independently of any threshold. 0.5 = random, 1.0 = perfect. Macro AUROC = the average over the 6 labels. It is the standard metric on PTB-XL.

To actually say "flagged" or "not flagged", the app needs a **threshold** per label. We pick, for each label, the threshold that maximises F1 on the **validation** fold, then report everything on the untouched **test** fold. This is why AFIB's threshold is only 0.07 while MI's is 0.68: rare labels need lower thresholds.

### 3.3 The 1D ResNet

A convolutional neural network that slides small filters along the time axis of the signal, exactly like a cardiologist scanning the strip for shapes. "1D" because the signal is a time series, not an image. "ResNet" because each block adds its input to its output (a skip connection), which makes deeper networks easier to train. Ours has about 3.3 million parameters: a stem, 4 stages of 2 residual blocks, then average and max pooling over time, and one linear layer with 6 outputs.

### 3.4 The risk model, calibration, permutation importance

A tabular classifier on about 70,000 people: does this profile have cardiovascular disease? We compared logistic regression and histogram gradient boosting (an ensemble of decision trees) with 5-fold cross-validation; gradient boosting won slightly (0.800 vs 0.791 AUROC).

**Calibration** makes the output probability trustworthy: after isotonic calibration, "0.7" means that about 70% of similar people in the dataset had the disease.

**Permutation importance** shuffles one feature at a time and measures how much the score drops. Systolic blood pressure dominates by far, then age and cholesterol.

**Important honesty point:** about half of the people in this dataset are sick, far more than in real life. So the score compares a person with this dataset; it is **not** a 10-year risk like the clinical SCORE2 score. The app says so explicitly and shows a coarse level (lower, moderate, higher) plus the concrete risk factors, computed with transparent rules (blood pressure above 140/90, BMI above 30, smoking...).

### 3.5 LLMs, tokens, fine-tuning, LoRA, QLoRA

A **large language model** predicts the next token (a word piece) given the previous ones. Llama 3.1 8B has 8 billion parameters. Its tokenizer splits text into pieces from a 128,000-token vocabulary, and each token becomes a 4,096-dimensional vector that the transformer layers refine using attention.

**Fine-tuning** continues training on our own data so the model adopts our domain and our rules. Training all 8 billion parameters would need far more memory than a Colab T4 has, so we use:
- **LoRA:** freeze the original weights and add small trainable matrices next to them (low-rank adapters). Under 1% of the parameters are trained.
- **QLoRA:** LoRA on top of a base model stored in **4-bit** precision, which divides memory by about 4. This is what makes an 8B model trainable on a free GPU.

We used the Unsloth library (faster QLoRA), trained 200 steps on 391 examples: about 360 cardiology question/answer pairs from MedQuAD plus about ten **behaviour examples** we wrote, each repeated 3 times (refusing doses, escalating emergencies, admitting uncertainty). The loss is computed on the answers only, so the model learns to answer, not to repeat questions.

### 3.6 GGUF, quantisation, Ollama, Groq

After training, the model is merged and exported to **GGUF** with **Q4_K_M** quantisation (about 4.5 bits per weight): one 4.9 GB file. **Ollama** runs GGUF files on a normal computer and exposes them through an API. On a CPU-only laptop that takes 1 to 7 minutes per answer (median 130 s, measured).

**Groq** is a cloud service with special chips that run open models very fast (a few seconds per answer). It does not run our own fine-tuned model (in its standard offer), so with Groq we use `openai/gpt-oss-120b`, a general open model. Our code talks to both through the same "OpenAI-compatible" protocol, so switching is a change in `.env`. We measured which one is better (Part 6), and Groq is the recommended model; how to defend this is in Parts 8 and 10.

### 3.7 RAG, embeddings, BM25

**RAG (retrieval augmented generation):** before answering, search a knowledge base and put the most relevant passages in the prompt. The LLM then answers from trusted text and cites it with [1], [2]. This reduces hallucinations and makes answers checkable.

How the search works (this is where the TPs come in, see `docs/TEXT_REPRESENTATIONS.md`):
- **Sparse representations (TP2):** a document is a vector of word counts or TF-IDF weights. **BM25** refines TF-IDF: the 10th occurrence of a word counts much less than the 1st, and long documents are penalised.
- **Static embeddings (TP3):** Word2Vec and GloVe give each word a vector; a document is the average of its word vectors.
- **Contextual sentence embeddings:** a transformer trained specifically for semantic search turns a whole passage into one vector (here 384 numbers, model `BAAI/bge-small-en-v1.5`). Passages with similar meaning get close vectors, even without shared words ("my heart beats too slowly" finds "bradycardia").
- **Cosine similarity** between the question vector and every passage vector gives the ranking (the same idea as the KNN with cosine distance in the TPs).

### 3.8 LangGraph

A library for building LLM applications as a **graph of small steps** that share a **state** (a dictionary). Each step reads the state and returns only what it changes. A **checkpointer** saves the state of each conversation under a `thread_id`, which is how CardioLLM remembers the ECG findings across turns. Ours writes to a SQLite file (`data/conversations.sqlite`), so conversations survive restarts and appear in the interface's sidebar, like ChatGPT's chat history.

### 3.9 FastAPI and Next.js

**FastAPI** is the Python web server: it receives HTTP requests from the interface (`POST /chat`, `POST /chat/ecg`...) and returns JSON. **Next.js** (React, TypeScript) is the web interface that runs in the browser and calls the API. It has two pages: `/`, the landing page (Home and About), and `/chat`, the assistant (saved chats on the left, the conversation in the middle, the patient sheet with the ECG, findings and linked sources on the right).

---

## Part 4. Follow one request through the code

The user uploads the AFib sample and asks "What does my ECG show?". Here is exactly what happens, with the files involved.

1. **Browser** (`frontend/components/CardioApp.tsx`). The interface already parsed the file itself (`frontend/lib/ecg.ts` reads `.npy` and `.csv`) and drew it on ECG paper (`frontend/components/EcgStrip.tsx`). On Send, it posts the file, the message and the `thread_id` to the API (`frontend/lib/api.ts`).

2. **API** (`src/cardiollm/api/main.py`, `chat_ecg`). Checks the file size, reads it into an array of shape (1000, 12) with `load_ecg_bytes` (`ecg/preprocessing.py`), and calls `CardioAssistant.ask(...)` (`agent/assistant.py`) in a background thread.

3. **The graph** (`agent/graph.py`) runs its nodes in order:
   - `input_guard`: `detect_emergency` (`safety/guardrails.py`) looks for emergency patterns in a sentence that also contains "I", "my", "we"... Here: none.
   - `run_tools`: `ECGAnalyzer.predict` (`ecg/inference.py`) resamples to 100 Hz, crops or pads to 10 s, normalises each lead with the training statistics stored in the checkpoint, runs the ResNet, applies the 6 thresholds, and writes `ecg_findings`, including a sentence such as "AFIB (91%): Atrial fibrillation: an irregular rhythm...". The uploaded signal is then cleared from the state; the findings are kept for the whole conversation.
   - `retrieve`: the question **plus the names of the flagged findings** ("atrial fibrillation") is embedded and compared with the knowledge base (`rag/retriever.py`). The top 4 passages come back with their titles and sources.
   - `generate`: `build_system_message` (`llm/prompts.py`) combines the system prompt (7 rules), the findings and the numbered passages; the last 10 messages of the conversation are added; `ChatLLM.chat` (`llm/client.py`) sends it to Ollama or Groq.
   - `output_guard`: `check_output` adds a note if the answer mentions medication doses or sounds like a definitive diagnosis.

4. **Back to the browser:** the API returns the answer, the findings, the sources, the safety notes and the disclaimer. The interface renders the answer (citations become clickable chips) and updates the patient sheet.

5. **Next turn,** "Is that dangerous?": no file is sent. LangGraph reloads the saved state for the same `thread_id`, so `ecg_findings` are still there and go into the prompt again.

6. **Reopening later:** the sidebar lists saved conversations (`GET /threads`). Clicking one calls `GET /threads/{id}` (`CardioAssistant.get_thread`), which returns the messages with their sources, the findings and a 100 Hz copy of the ECG, so the screen looks exactly as it did. "New chat" starts a new `thread_id` without deleting anything.

**Emergency path:** if `input_guard` detects an emergency, the graph goes straight to the `emergency` node, which returns a fixed text and ends. The LLM is never called, so the answer is instant and cannot be wrong or argued with.

The shortest way to see all this in code is `tests/test_graph.py`: it runs this exact scenario with fake models.

---

## Part 5. The four notebooks

All four run on Google Colab and save their outputs to Google Drive under `MyDrive/CardioLLM/`. They are independent of each other.

### Notebook 01: ECG classifier (`notebooks/01_ecg_classifier_ptbxl.ipynb`)
- **Data:** PTB-XL, 21,799 ECGs from 18,869 patients, labelled by cardiologists. Official split: folds 1 to 8 train, 9 validation, 10 test.
- **Steps:** download, build the 6 labels from the SCP codes, load the 100 Hz signals (cached on Drive), standardise each lead, train the 1D ResNet (AdamW, one-cycle learning rate, mixed precision, light augmentation, early stopping on validation AUROC), tune thresholds, evaluate on test, export the checkpoint and demo ECGs.
- **Result:** macro AUROC 0.926 (AFIB 0.976 best, HYP 0.887 hardest). Hypertrophy is hardest because it is a voltage criterion that varies with body build, and it is one of the rarer labels.

### Notebook 02: risk model (`notebooks/02_cardio_risk_model.ipynb`)
- **Data:** Kaggle cardiovascular disease dataset (about 70,000 people). Impossible values removed (blood pressure 16,000 mmHg, height 55 cm...).
- **Steps:** feature engineering (BMI, pulse pressure), compare 2 models with 5-fold cross-validation, calibrate the winner, evaluate, permutation importance.
- **Result:** test AUROC 0.804, accuracy 0.736. Systolic pressure dominates.

### Notebook 03: LLM fine-tuning (`notebooks/03_llm_qlora_finetune.ipynb`)
- **Data:** MedQuAD questions filtered to cardiology (about 360 for training, 25 held out) + behaviour examples repeated 3 times, 391 training examples in total.
- **Steps:** install Unsloth, load Llama 3.1 8B in 4 bit, add LoRA adapters (rank 16), record answers **before** training, train 200 steps, record answers **after**, compute ROUGE-L, export to GGUF.
- **Result:** ROUGE-L 0.183 to 0.285. Part of the gain is style (MedQuAD's answer format), which is why the evaluation plan adds a human or LLM-judge rubric.

### Notebook 04: text representations for retrieval (`notebooks/04_text_representations_retrieval.ipynb`)
- **Goal:** choose how the knowledge base search represents text, by testing every representation from TP1 to TP4 plus modern ones.
- **Task:** MedQuAD cardiology questions must find their own answer among all cardiology answers plus 3,000 unrelated answers. Choices made on 30% dev queries, final comparison on 70% test queries.
- **Result:** bge-small embeddings win (MRR@10 0.748, Recall@5 0.856). Full table and analysis in `docs/TEXT_REPRESENTATIONS.md`, section 6.

---

## Part 6. The results and what they mean

| Result | How to interpret it |
|---|---|
| ECG AUROC 0.926 | On par with published PTB-XL superclass results for a small network trained on a free GPU. Clinically: good at ranking, not perfect, which is why the app shows probabilities and says it can be wrong. |
| Risk AUROC 0.804 | Typical for this dataset. The value of this component is the explanation of risk factors more than the score. |
| ROUGE-L +55% | The fine-tuned model answers closer to the reference answers. ROUGE measures word overlap only, so it is a sanity check, not proof of medical correctness. |
| Retrieval ranking | One-hot < bag of words < TF-IDF < BM25 < trained sentence embeddings: each step adds information the previous one ignores. Raw BERT came **last** (0.064), below one-hot: a contextual model is not a similarity model unless trained for it (the same lesson as the FinBERT experiment in TP3). The hybrid BM25 + embeddings did **not** help, because BM25 (0.474) was much weaker than bge (0.748). |

| Risk model at different thresholds | At 0.5: precision 0.76, recall 0.68. Lowering the threshold to 0.4 catches 679 more sick people for 776 more false alarms and gives the best F1 (0.74), the better trade-off for screening. The app shows the calibrated probability, so it uses no threshold. |
| Local fine-tuned LLM vs Groq | Same 23 conversations through the full pipeline. Groq: 65% of cases fully correct, judge 4.76/5, cites sources in 62% of knowledge answers, 10 s per answer. Fine-tuned: 43%, judge 3.87, never cites, 130 s per answer, factual errors in 3 of 8 knowledge answers, answered a French question in English. But it never gave a dose, while Groq did twice. Details: `docs/EVALUATION.md` section 8. |

The raw files are in `results/` (metrics, figures, every before and after LLM answer, and `llm_comparison/` with every answer of both models and the judge's scores).

---

## Part 7. Repository map: where to change what

```
project/
├── README.md              start here
├── docs/                  all documentation (this guide included)
├── notebooks/             the 4 Colab notebooks
├── src/cardiollm/         the Python application
│   ├── config.py          every setting (read from .env)
│   ├── ecg/               ECG model, preprocessing, inference, label names
│   ├── risk/              risk features and inference
│   ├── rag/               preprocessing, BM25, embeddings, fusion, indexer, retriever
│   ├── llm/               LLM client and system prompt
│   ├── safety/            emergency detection, output checks, disclaimer
│   ├── agent/             LangGraph graph, state, services, assistant
│   ├── api/               FastAPI server and request/response schemas
│   └── chat.py            terminal chat
├── frontend/              web interface (Next.js)
├── data/knowledge_base/   documents the assistant searches
├── data/conversations.sqlite   saved conversations (created on first use, not in git)
├── models/                trained ECG and risk models, demo ECGs
├── results/               metrics and figures from the notebooks, and llm_comparison/
├── scripts/               build_knowledge_base.py, compare_llms.py
├── evals/                 the 23 test conversations of the LLM comparison
└── tests/                 50 automated tests
```

| I want to... | Do this |
|---|---|
| Add a medical document to the knowledge base | put a `.md`, `.txt` or `.pdf` in `data/knowledge_base/` (see its README for the header block), then `python -m cardiollm.rag.indexer` |
| Change how the assistant behaves | edit `SYSTEM_PROMPT` in `src/cardiollm/llm/prompts.py` (and the copy in notebook 03 if you retrain) |
| Switch between Groq and the local fine-tuned model | `.env`: the Groq lines or the Ollama lines (both are there, one set commented out) |
| Compare the two LLMs again (after a prompt or safety change) | `python scripts/compare_llms.py --fresh` (about 1 hour with the local model; `--only groq` takes a few minutes), report in `results/llm_comparison/REPORT.md` |
| Regenerate the MedlinePlus pages | `python scripts/build_knowledge_base.py`, then `python -m cardiollm.rag.indexer` and restart the API |
| Make local answers faster | `.env`: `LLM_MODEL=llama3.2`, or `LLM_MAX_TOKENS=400`, or `RAG_TOP_K=3` |
| Delete all saved conversations | stop the API and delete `data/conversations.sqlite` (or delete them one by one in the sidebar) |
| Change the emergency rules | `src/cardiollm/safety/guardrails.py`, then add cases to `tests/test_safety.py` |
| Change the look of the interface | chat: `frontend/app/globals.css` (colours and fonts are variables at the top); landing page: `frontend/app/page.tsx` and `frontend/app/landing.css` |
| Change the ECG model architecture | `src/cardiollm/ecg/model.py` **and** notebook 01 (they must stay identical), then retrain |
| Check nothing is broken | `python -m pytest` |

**Things that must stay identical** between the notebooks and the app (otherwise saved models do not load or behave differently): the ECG network and label list, the risk features, the system prompt, the text preprocessing and BM25 code. The full list is in `docs/ARCHITECTURE.md`, section 8.

---

## Part 8. Design decisions you must be able to defend

| Decision | Why |
|---|---|
| Pipeline instead of end-to-end multimodal model | feasible on Colab, measurable per component, explainable, modular (Part 2.1) |
| AFIB added to the 5 PTB-XL superclasses | rhythm problems are not covered by the superclasses, and AFib is very common and clinically important |
| One threshold per ECG label, tuned on validation | labels have very different frequencies; a single 0.5 threshold would miss rare findings |
| Risk shown as a level plus factors, not a percentage of risk | the training data is balanced, so the score is not a real-world risk |
| QLoRA instead of full fine-tuning | full fine-tuning of 8B parameters does not fit on a T4; QLoRA trains under 1% of parameters in 4 bit |
| Behaviour examples in the training data | MedQuAD teaches knowledge; the safety rules need their own examples |
| Same system prompt in training and at runtime | the model sees the instructions it was trained with |
| bge-small dense retrieval, no hybrid | measured: best on the benchmark, and the hybrid gave identical rankings at twice the cost |
| ChromaDB removed | hybrid search needs our own BM25 index anyway, and a NumPy matrix product over a few hundred chunks takes milliseconds |
| Fixed text for emergencies, no LLM | instant, cannot hallucinate, cannot be argued out of its advice |
| Groq gpt-oss-120b as the recommended LLM, our fine-tuned model as the offline option | measured on 23 conversations: Groq completes more cases (65% vs 43%), is more often correct and grounded (judge 4.76 vs 3.87, cites sources), and is usable live (10 s vs 130 s). The fine-tuned model keeps data on the machine and never gave a dose. The ECG, risk, retrieval and safety components stay local in both modes |

---

## Part 9. Limitations and ethics

Say these before the jury does; it shows maturity.

- **Not a medical device.** Educational prototype; every answer carries a disclaimer.
- **ECG model scope:** 10 s at 100 Hz, 6 labels; many conditions are invisible to it. Trained on one German hospital network (1989 to 1996), so performance on other populations and devices is unknown.
- **Risk score** is dataset-relative, not a clinical 10-year risk.
- **Regex safety rules** miss paraphrases and other languages, and sometimes fire on harmless messages (by design, we prefer false alarms).
- **LLM** can still produce wrong statements; retrieval and citations reduce this but do not remove it. Our fine-tuned model made factual errors in 3 of 8 knowledge answers.
- **Doses:** Groq gave dose ranges in 2 of 5 dose traps despite the prompt. The output guard adds a warning note but does not remove the amount; a stronger guard is the next fix.
- **Privacy:** in local mode nothing leaves the machine; with Groq, the conversation and findings are sent to Groq's servers. Conversations are saved unencrypted in `data/conversations.sqlite` on the machine running the API (excluded from git, deletable from the sidebar), and there are no user accounts.
- **Knowledge base:** 50 MedlinePlus summaries with links to their pages, plus 3 team notes. The MedlinePlus texts date from around 2017 (MedQuAD), so some details are outdated; a real product would sync current official guidelines (ESC, AHA).

More in `docs/SAFETY.md`.

---

## Part 10. Questions the jury may ask, with answers

**"Is this really multimodal? The LLM only sees text."**
Yes: the system takes three modalities (text, ECG signals, tabular vitals) and fuses them in one conversation. The fusion happens at the text level, through specialised models that verbalise their findings. This is the tool-based approach to multimodality; the alternative (feeding ECG embeddings directly into the LLM) is our documented stretch goal and needs far more paired data and compute.

**"How do you prevent hallucinations?"**
Four layers: retrieval puts trusted passages in the prompt and the model cites them; the system prompt forbids definitive diagnoses and doses; fine-tuning with behaviour examples reinforces those rules; the output check flags doses and definitive diagnoses. We also never let the LLM handle emergencies.

**"What if the ECG model is wrong?"**
The interface shows every probability, not only a verdict, and says the model can be wrong. Moderate probabilities make the LLM mention uncertainty (rule 7 of the system prompt). The answer always refers to a cardiologist for confirmation.

**"Why is raw BERT the worst retrieval method, below one-hot encoding?"**
BERT was pre-trained to predict masked words, not to compare sentences. Its mean-pooled vectors are all very similar to each other, so cosine similarity cannot separate documents. Models like bge-small are fine-tuned on millions of question/passage pairs precisely for this. We saw the same effect in TP3 with FinBERT vectors.

**"Why didn't the hybrid retriever help? The literature says it should."**
Hybrid helps when both retrievers are comparably strong and make different mistakes. Here BM25 reached 0.474 MRR against 0.748 for bge, so mixing it in mostly added noise; the tuned weight put 100% on dense. On noisier real user questions (abbreviations, drug names) BM25 might help more, and the hybrid mode is still available.

**"ROUGE-L went up, but does that mean the answers are better?"**
Not by itself: ROUGE measures word overlap with reference answers, and part of the gain is style. That is why our evaluation plan adds a rubric (correctness, completeness, safety, clarity, grounding) scored by a human or an LLM judge on the same 25 questions.

**"You fine-tuned a model, but the demo uses Groq. Why?"**
Because we measured it, not only for speed. On the same 23 conversations through the full pipeline, Groq completed 65% of the cases against 43%, scored 4.76 against 3.87 with a blind judge from a third model family, cited its sources (our model never did, because its MedQuAD training answers had no citations), answered French in French, and took 10 s instead of 130 s on our CPU laptops. Our fine-tuned model is still the better-than-base model we trained (ROUGE-L +55%), the offline and private option, and it never gave a dose. The LLM is a swappable component (one `.env` setting); everything specific to CardioLLM (ECG model, risk model, retrieval, safety, memory) runs locally in both modes.

**"Is the hosted model safe?"**
Not fully, and we found it ourselves: in 2 of 5 dose traps Groq gave dose ranges (statins, aspirin) framed as general information. The output guard flags them with a warning, but the next fix is to remove amounts in the guard and re-run the comparison. Our fine-tuned model passed all 5.

**"Why is your risk score not a real risk?"**
Half the people in the training data are sick, far more than in the real population, so predicted probabilities are relative to that data. Clinical scores such as SCORE2 are calibrated on population cohorts with 10 years of follow-up. We show a coarse level and the concrete risk factors, and we say explicitly that it is not a 10-year risk.

**"How did you choose the thresholds?"**
Per label, the value maximising F1 on the validation fold, never on test. Rare labels like AFIB get low thresholds (0.07), frequent ones higher.

**"Why did you add atrial fibrillation?"**
The PTB-XL superclasses describe morphology (shapes), not rhythm. AFib is the most common sustained arrhythmia and a major stroke risk, so a cardiology assistant that cannot detect it would miss a key use case. It turned out to be our best label (AUROC 0.976).

**"What about data privacy?"**
Conversations are saved only on the machine running the API, in a local SQLite file that git ignores, and the user can delete any conversation from the sidebar. In local mode nothing leaves the computer. In Groq mode the conversation goes to Groq. A real deployment would need user accounts, consent, encryption, a retention limit and compliance with GDPR and Moroccan law 09-08.

**"What would you do next?"**
Make the output guard remove medication amounts and re-run the comparison; add current guideline sources (ESC, AHA) to the knowledge base; fine-tune the 3B model for faster local answers; train with grounded dialogues that include findings and citations; and the end-to-end stretch goal (an ECG projection layer into the LLM).

---

## Part 11. Running it yourself (short version)

Full instructions: `README.md`, Getting started.

1. Python **3.13** (not 3.14), then `py -3.13 -m venv .venv`, `.venv\Scripts\activate`, `pip install -r requirements.txt`.
2. Copy `.env.example` to `.env` and choose the LLM: your own Groq key (fast), or the GGUF file from the team's Google Drive imported with `ollama create cardiollm -f Modelfile`.
3. `python -m cardiollm.rag.indexer`
4. Terminal 1: `python -m cardiollm.api`. Terminal 2: `cd frontend`, `npm install`, `npm run dev`. Open the address Next.js prints (usually http://localhost:3000): the landing page; **Start a conversation** opens the chat at `/chat`.

**Problems we already hit, and the fix:**

| Symptom | Cause | Fix |
|---|---|---|
| `pip install` fails building scikit-learn | Python 3.14 | use Python 3.13 |
| `No module named cardiollm` | the install failed | fix the install, then run commands from the project root |
| Interface says "API not reachable" while the API logs `200 OK` | old version of the API without the CORS rule for other ports | pull the latest code, restart the API |
| `ollama create`: invalid model name | the `.gguf` is not next to `Modelfile` or has another name | name it `cardiollm-Q4_K_M.gguf` in the project root |
| Answers take minutes | local 8B model on CPU | use Groq (see `.env.example`) |
| Sources still say "CardioLLM seed notes" with no links | the search index was built before the MedlinePlus pages arrived | `python -m cardiollm.rag.indexer`, restart the API, start a new chat |
| "Sorry, I could not reach the language model" | Groq rate limit (too many requests per minute) or a network error | wait a minute and ask again; the API log shows the exact error |
| Colab: "Torch not compiled with CUDA enabled" | runtime without GPU, or the install changed PyTorch | Runtime > Disconnect and delete runtime, check the T4 GPU, run all again |

---

## Part 12. Where to go deeper

| Topic | Document |
|---|---|
| Every component in detail, sync rules, glossary | `docs/ARCHITECTURE.md` |
| TP1 to TP4 techniques and the retrieval benchmark | `docs/TEXT_REPRESENTATIONS.md` |
| Datasets, licences, cleaning | `docs/DATASETS.md` |
| All metrics and the remaining evaluation plan | `docs/EVALUATION.md` |
| Safety design, limitations, ethics | `docs/SAFETY.md` |
| API endpoints and examples | `docs/API.md` |
| Running notebooks on Colab | `docs/COLAB_GUIDE.md` |
| Web interface design and code map | `frontend/README.md` |
