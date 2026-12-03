# Knowledge base

Documents in this folder are indexed by `python -m cardiollm.rag.indexer` and retrieved at
answer time, so the LLM can ground its answers and cite sources. Each source shown in the
interface is one document: passages from the same document are merged under one number.

## What is here

| Folder / files | Content | Cited as |
|---|---|---|
| `medlineplus/` (50 files) | MedlinePlus health-topic summaries for cardiovascular topics (heart attack, atrial fibrillation, heart failure, high blood pressure, stroke, cholesterol...). Built by `scripts/build_knowledge_base.py` from the MedQuAD dataset (CC BY 4.0). | "MedlinePlus, U.S. National Library of Medicine", with a link to the page on medlineplus.gov |
| `ecg_basics.md`, `emergency_warning_signs.md`, `cardiovascular_risk_factors.md` | Topics MedlinePlus does not cover in the way the app needs (what the 6 ECG labels mean, red-flag symptoms, how to read the risk model). | "CardioLLM team note", no link |

The four first team notes that overlapped with MedlinePlus are kept in `data/seed_notes_archive/`
and are no longer indexed.

**Limitation:** the MedlinePlus texts are the versions collected in MedQuAD (around 2017). Some
details have changed since (for example the blood pressure thresholds in later guidelines). Each
file says so, and the link opens the current page.

## Adding documents

Supported formats: `.md`, `.txt`, `.pdf`. Start markdown files with a header block so citations
show a proper title and link:

```
---
title: Atrial fibrillation
source: Name of the organisation
url: https://...
---
```

Only add text you are allowed to reuse (public domain or an open license), then rebuild the
index with `python -m cardiollm.rag.indexer`.
