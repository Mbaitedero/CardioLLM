# models/

Trained artifacts live here. The small ones are **committed to git**, so they arrive with `git clone`. Only the LLM is too big for GitHub and comes from Google Drive.

| File | Produced by | How you get it |
|---|---|---|
| `ecg/ecg_resnet1d.pt` (13 MB) | notebook 01 | in the repository |
| `ecg/samples/*.npy`, `*.csv` (demo ECGs, true label in `samples.json`) | notebook 01 | in the repository |
| `risk/risk_model.joblib` (2 MB, needs scikit-learn 1.6.1) | notebook 02 | in the repository |
| `rag_index/` (BM25 + embeddings) | `python -m cardiollm.rag.indexer` | build it locally (about 1 min) |
| `cardiollm-Q4_K_M.gguf` (4.9 GB) | notebook 03 | Google Drive `CardioLLM/llm/gguf/`; put it in the project root next to `Modelfile`, then `ollama create cardiollm -f Modelfile` |

The app starts even when some of these are missing; `GET /health` tells you what is loaded.
