# Knowledge base

Documents in this folder are indexed by `python -m cardiollm.rag.indexer` and
retrieved at answer time, so the LLM can ground its answers and cite sources.

## What is here now

The `.md` files are **seed notes written by the team for development**. They
summarise well-established, general cardiology knowledge so the pipeline works
from day one. They are not official guidance.

## What to add before the final demo

Replace or extend the seed notes with trusted public sources, for example:

- ESC (European Society of Cardiology) guideline summaries and patient pages
- AHA (American Heart Association) patient education pages
- WHO fact sheets on cardiovascular diseases and hypertension
- NHS / MedlinePlus pages on specific conditions

Supported formats: `.md`, `.txt`, `.pdf`. For markdown, start the file with a
header block so citations show a proper title and link:

```
---
title: Atrial fibrillation
source: AHA patient education
url: https://www.heart.org/...
---
```

Check each source's licence before redistributing it, and re-run the indexer
after every change.
