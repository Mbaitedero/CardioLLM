# Running the notebooks on Google Colab

## Before you start

1. Upload the `notebooks/` folder to your Google Drive (or open each notebook with **File > Upload notebook** in Colab).
2. In each notebook: **Runtime > Change runtime type > T4 GPU > Save**.
3. Run with **Runtime > Run all**. The first cell that mounts Google Drive asks for permission once.

Everything is saved under **`MyDrive/CardioLLM/`**, so a disconnect never loses finished work.

```
MyDrive/CardioLLM/
├── ecg/
│   ├── ptbxl_100hz_cache.npz     cache of the loaded signals (speeds up re-runs)
│   ├── best_state.pt             best weights during training
│   ├── ecg_resnet1d.pt           ➜ copy to models/ecg/
│   ├── metrics.json, per_class_metrics.csv
│   └── samples/                  ➜ copy to models/ecg/samples/ (demo ECG files)
├── risk/
│   ├── risk_model.joblib         ➜ copy to models/risk/
│   └── metrics.json
└── llm/
    ├── checkpoints/              training checkpoints (resume after disconnect)
    ├── lora/                     LoRA adapters
    ├── gguf/cardiollm-Q4_K_M.gguf  ➜ copy next to Modelfile
    └── eval/                     before/after answers, summary.json, training_log.csv
└── retrieval/                    notebook 04
    ├── results_test.csv          every representation compared
    ├── best_config.json          chosen configuration ➜ paste its .env lines into the project's .env
    └── figures/
```

## Order and timings (T4 GPU)

| # | Notebook | First run | What takes time |
|---|---|---|---|
| 01 | ECG classifier | 25 to 35 min | download (5 to 10 min), reading 21k files (10 to 15 min), training (5 to 10 min) |
| 01 | (re-run) | about 10 min | cache on Drive skips download and reading |
| 02 | Risk model | about 5 min | cross-validation; no GPU needed |
| 03 | LLM fine-tuning | 1.5 to 2 h | baseline answers (10 min), training (30 to 45 min), evaluation (10 min), GGUF export (15 to 25 min) |
| 04 | Text representation benchmark | 25 to 35 min (about 1 h on CPU) | Word2Vec training, encoding the corpus with 5 contextual models |

All four notebooks are independent; the order only matters for the final app. Notebook 04 also runs on a CPU runtime if your GPU quota is used up.

## Free Colab limits and how the notebooks handle them

| Limit | What we do |
|---|---|
| Sessions disconnect after inactivity or about 12 h max | all outputs go to Drive; notebook 03 saves a training checkpoint every 50 steps and **resumes automatically** when re-run |
| GPU quota can run out for the day | run notebook 02 on CPU, or wait and continue the next day; use one team member's account per notebook |
| About 12.7 GB of RAM | the ECG data fits; for notebook 03, if GGUF export runs out of memory, restart the runtime and export from the saved adapters (instructions in the notebook) or use the 3B model |
| About 15 GB of GPU memory on a T4 | the 8B model only fits in 4 bit (QLoRA); keep batch size 2 with gradient accumulation |
| Temporary disk is wiped at disconnect | datasets are re-downloaded automatically (PTB-XL comes from the Drive cache) |

Tip: keep the Colab tab open and visible during long runs.

## Getting the artifacts to your machine

Download the files marked ➜ above from Google Drive (right click > Download) and place them as described in `models/README.md`. With Google Drive for Desktop installed you can also copy them directly from the synced folder.

## scikit-learn version

Notebook 02 prints the scikit-learn version it used. Pickled models are only guaranteed to load with the **same** version, so after `pip install -r requirements.txt` run:

```bash
pip install scikit-learn==<version printed by notebook 02>
```

Alternatively, run notebook 02 locally in Jupyter (it falls back to an `artifacts/` folder when Google Drive is not available).

## Troubleshooting

| Problem | Fix |
|---|---|
| `No GPU` message | Runtime > Change runtime type > T4 GPU, then Runtime > Restart and run all |
| PTB-XL download fails | open https://physionet.org/content/ptb-xl/1.0.3/, copy the ZIP link into `PTBXL_URL` |
| `kagglehub` asks for credentials | create a token on Kaggle (Settings > Create New Token) or download `cardio_train.csv` manually and set `CSV_PATH` |
| Unsloth install or import error | copy the first cell of the latest official Unsloth notebook (https://github.com/unslothai/notebooks) into notebook 03's install cell, then restart the runtime |
| CUDA out of memory in notebook 03 | lower `MAX_SEQ_LEN` to 1024, or use `unsloth/Llama-3.2-3B-Instruct-bnb-4bit` |
| Training resumed when you wanted a fresh run | delete `MyDrive/CardioLLM/llm/checkpoints/` |
| ECG notebook uses an old cache after you changed labels | delete `MyDrive/CardioLLM/ecg/ptbxl_100hz_cache.npz` |
