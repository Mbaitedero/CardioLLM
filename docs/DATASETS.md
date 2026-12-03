# Datasets

Every dataset used by CardioLLM, why we use it, how we process it, and what to cite.

## 1. PTB-XL (ECG classifier, notebook 01)

| | |
|---|---|
| What | 21,799 clinical 12-lead ECGs of 10 s from 18,869 patients, annotated by cardiologists with SCP-ECG statements |
| Version | 1.0.3 |
| Where | https://physionet.org/content/ptb-xl/1.0.3/ (open access, no registration) |
| Licence | Creative Commons Attribution 4.0 (CC BY 4.0) |
| Size | about 1.7 GB zipped (includes 100 Hz and 500 Hz versions); we only load the 100 Hz files |
| Citation | Wagner P. et al., "PTB-XL, a large publicly available electrocardiography dataset", *Scientific Data* 7, 154 (2020) |

**Files we use:** `ptbxl_database.csv` (one row per ECG: `scp_codes`, `strat_fold`, `filename_lr`), `scp_statements.csv` (maps each code to `diagnostic_class`), `records100/` (WFDB signal files).

**Label construction:**
- Each diagnostic SCP code is mapped to its superclass: `NORM` (normal), `MI` (myocardial infarction), `STTC` (ST/T change), `CD` (conduction disturbance), `HYP` (hypertrophy).
- `AFIB` is added when the rhythm code `AFIB` is present.
- A record can have several labels. Records with no label are dropped.

**Splits:** PTB-XL provides 10 stratified folds with patients kept in a single fold. We follow the recommended split: folds 1 to 8 train, 9 validation, 10 test. This keeps our numbers comparable with the PTB-XL benchmark (Strodthoff et al., 2021).

**Caching:** notebook 01 saves the loaded signals as a compressed float16 array on Google Drive (`ptbxl_100hz_cache.npz`, about 400 MB), so later runs skip the download and the slow file reading.

## 2. Cardiovascular Disease dataset (risk model, notebook 02)

| | |
|---|---|
| What | about 70,000 records of patient examination data with a binary target `cardio` (presence of cardiovascular disease) |
| Where | https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset |
| Licence | check the Kaggle page before redistributing; we do not commit the data, only download it |
| File | `cardio_train.csv`, separator `;` |

**Columns:** `age` (days), `gender` (1 women, 2 men), `height` (cm), `weight` (kg), `ap_hi` / `ap_lo` (systolic / diastolic BP, mmHg), `cholesterol` and `gluc` (1 normal, 2 above normal, 3 well above normal), `smoke`, `alco`, `active` (0/1), `cardio` (target).

**Cleaning (documented in the notebook):** the raw file contains impossible values (negative or extreme blood pressures, very small heights). We keep systolic 80 to 250, diastolic 40 to 160, diastolic below systolic, height 120 to 220 cm, weight 30 to 200 kg. A small share of rows (a few percent) is removed; the notebook prints the exact number.

**Caveat:** classes are roughly balanced (about half positive), far from the real prevalence, so model outputs are relative to this dataset. See ARCHITECTURE.md, section 5.2.

## 3. MedQuAD (LLM fine-tuning in notebook 03, retrieval benchmark in notebook 04)

| | |
|---|---|
| What | about 16,400 medical question/answer pairs built from 12 trusted NIH websites (MedlinePlus, NHLBI, GARD, NIDDK...) |
| Where | Hugging Face mirror `keivalya/MedQuad-MedicalQnADataset` (columns `qtype`, `Question`, `Answer`); original at https://github.com/abachaa/MedQuAD |
| Licence | the original MedQuAD is released under CC BY 4.0 (check the original repository) |
| Citation | Ben Abacha A., Demner-Fushman D., "A question-entailment approach to question answering", *BMC Bioinformatics* 20, 511 (2019) |

**Processing:** keep questions matching a cardiovascular keyword regex (heart, cardiac, coronary, arrhythmia, atrial, hypertension, blood pressure, cholesterol, stroke, valve, ECG...), drop duplicates and very short answers, collapse whitespace, cut answers above 2,500 characters at a sentence boundary. 25 pairs are held out for evaluation.

**Behaviour examples:** about ten dialogues written by the team in notebook 03 to teach the safety rules (no doses, emergencies, uncertainty). Review and extend them as a team; they strongly shape the model's behaviour.

**Also used in notebook 04** as a retrieval benchmark: questions as queries, answers as documents (all cardiology answers + 3,000 random other answers as distractors), split 30% dev / 70% test. Word2Vec is trained there on all MedQuAD questions and answers (unsupervised).

## 4. Pretrained text models (notebook 04 and the app)

| Model | Use | Source |
|---|---|---|
| GloVe 100d (Wikipedia + Gigaword) | static embedding baseline (TP3) | `gensim` downloader, `glove-wiki-gigaword-100` |
| `bert-base-uncased` | raw contextual vectors baseline | Hugging Face |
| `sentence-transformers/all-MiniLM-L6-v2` | general sentence embeddings | Hugging Face |
| `BAAI/bge-small-en-v1.5` | retrieval embeddings, default in the app | Hugging Face |
| `NeuML/pubmedbert-base-embeddings` | biomedical sentence embeddings | Hugging Face |
| `intfloat/multilingual-e5-small` | multilingual retrieval embeddings | Hugging Face |
| NLTK stopwords and WordNet | preprocessing (TP1) | downloaded by NLTK on first use |

## 5. Knowledge base (RAG)

`data/knowledge_base/` holds the documents indexed for retrieval: 50 MedlinePlus health-topic summaries on cardiovascular topics, taken from the MedQuAD dataset (Ben Abacha and Demner-Fushman, 2019, CC BY 4.0, https://github.com/abachaa/MedQuAD) by `scripts/build_knowledge_base.py`, each linked to its medlineplus.gov page, plus three notes written by the team. The MedlinePlus texts date from the MedQuAD collection (around 2017), so a few details are outdated; the links open the current pages. Any new document must carry `source` and `url` in its header block and be reusable under its license.

## 6. Data protection

All datasets are public and de-identified. Conversations, including the vitals users enter and a 100 Hz copy of uploaded ECGs, are saved in `data/conversations.sqlite` on the machine running the API, so they can be reopened later. That file is excluded from git, and any conversation can be deleted from the interface. If the project is ever deployed beyond a demo, uploads would be health data under GDPR and Moroccan law 09-08 and would need consent, minimisation and secure storage.
