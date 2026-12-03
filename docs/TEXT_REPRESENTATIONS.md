# Text representations in CardioLLM (link with TP1 to TP4)

This document lists every way CardioLLM turns text into something a model can use, explains which NLP TP each one comes from, and describes the benchmark (notebook 04) that chose the representation used for retrieval.

## 1. Overview

| Where in CardioLLM | Representation | Comes from | Code |
|---|---|---|---|
| Knowledge base search, sparse side | TP1/TP4 preprocessing + **BM25** weights | TP1 (pipeline), TP2 (TF-IDF, refined into BM25) | `rag/text_preprocessing.py`, `rag/bm25.py` |
| Knowledge base search, dense side | **sentence embeddings** from a retrieval-trained transformer (default bge-small, 384 dimensions) | TP3 (from static to contextual vectors) | `rag/dense.py` |
| Knowledge base search, final ranking | **hybrid** fusion of both rankings (RRF or weighted) | new | `rag/fusion.py` |
| The LLM itself | byte-level BPE subword tokens (128k vocabulary) + 4096-dimensional contextual embeddings, adapted by QLoRA | beyond the TPs (course on transformers) | notebook 03 |
| ECG and risk results given to the LLM | **verbalisation**: numbers turned into sentences ("AFIB (91%): atrial fibrillation, an irregular rhythm...") | data-to-text | `ecg/labels.py`, `ecg/inference.py`, `risk/inference.py` |
| Safety checks | regular expressions over raw text | rule-based NLP | `safety/guardrails.py` |
| Fine-tuning data selection | keyword regular expression | rule-based NLP | notebook 03 |
| Evaluation of generated answers | ROUGE-L (longest common subsequence of words) | lexical overlap | notebook 03 |

## 2. Why retrieval is where the TP techniques matter

The TPs compared representations for **classification** (spam vs ham, financial sentiment). CardioLLM's classifiers work on signals and tabular data, not text, so there is no text classification task with real labels in the app. The place where the choice of text representation decides the quality of the answers is **retrieval**: if the right passage is not found, the LLM cannot cite it. Retrieval with cosine similarity is also exactly what the TPs' **KNN with cosine distance** does: find the nearest documents to a query vector. So notebook 04 reuses the TP representations and replaces "nearest training message → its label" with "nearest knowledge base passage → given to the LLM".

## 3. The benchmark (notebook 04)

**Task:** given a patient question, rank the documents so that the answer written for that question comes first.

**Data:** MedQuAD. Corpus = all cardiovascular answers + 3,000 random non-cardiology answers as distractors. Queries = the cardiovascular questions; each has exactly one correct document (duplicate answers are merged).

**Protocol (as in TP3 and TP4):** every choice (preprocessing variant, BM25 `k1` and `b`, best dense model, fusion weight) is made on the **dev** queries (30%). The final comparison uses only the **test** queries (70%).

**Metrics:** Recall@1, Recall@5, Recall@10, MRR@10, plus cost: vector dimension, index build time, milliseconds per query. Recall@5 matters most in practice, because the app gives the top 4 passages to the LLM. Ties in scores get the average rank, so a method that scores every document equally is not rewarded.

**Methods compared (19):**

| Family | Methods | TP |
|---|---|---|
| Preprocessing ablation | minimal, + stopwords, + stemming, + lemmatisation, + medical abbreviations, combinations | TP1, TP4 ablation |
| Sparse | one-hot, bag of words, bag of n-grams (1 to 2), TF-IDF, TF-IDF n-grams (sublinear) | TP2, TP4 |
| Sparse, new | BM25 with tuned `k1`, `b` | refinement of TP2 |
| Static embeddings | Word2Vec skip-gram and CBOW trained on MedQuAD (mean, IDF-weighted mean), GloVe 100d (mean, IDF-weighted) | TP3, TP4 |
| Contextual | BERT base mean pooling (not trained for retrieval), all-MiniLM-L6-v2, bge-small-en-v1.5 with and without its query prefix, PubMedBERT embeddings, multilingual-e5-small | TP3 (FinBERT experiment), new |
| Hybrid | BM25 + best dense model, with RRF and with tuned weighted fusion | new |

**Selection rule (TP4 style):** among methods the app can run, the best test MRR@10 wins; methods within 0.01 of it are treated as ties, and the fastest tie wins. A paired bootstrap (2,000 resamples of the test queries) reports how often the winner beats the runner-up. The notebook then prints the `.env` lines for the app and saves `best_config.json`.

**Applying the result:** paste the printed lines into `.env`, then rebuild the index with `python -m cardiollm.rag.indexer`. The app's code for preprocessing, BM25, fusion and encoding is the same code as the notebook's, so the benchmark measures exactly what the app runs.

## 4. Hypotheses to check in the report

These are expectations from the TPs and the information retrieval literature, **not results**. Confirm or refute them with your numbers.

1. **BM25 beats TF-IDF**, thanks to term saturation and length normalisation (documents here are long answers, unlike SMS).
2. **Averaged static embeddings are weak for retrieval.** As TP3 showed for sentiment, the mean of word vectors loses word order and blurs topics; long documents make this worse. A domain Word2Vec should still beat GloVe (TP3's finding), partly because GloVe lacks many medical terms (check `query_vocab_coverage`).
3. **Raw BERT vectors are far below retrieval-trained models**, the same lesson as the "FinBERT vectors + KNN" experiment in TP3: contextual is not enough, the model must be trained for similarity.
4. **The bge query prefix helps** short questions.
5. **Hybrid beats both of its parts**, because lexical and semantic errors differ.
6. **Medical abbreviation expansion matters more for real user questions than for MedQuAD**, whose questions are already written in full words.

## 5. TP1 techniques considered but not used, and why

| Technique | Decision |
|---|---|
| Language detection (langdetect) | Not needed now: the knowledge base is English. multilingual-e5 is benchmarked as the option for French questions. |
| Spelling correction (TextBlob) | Rejected: it "corrects" rare medical words and drug names into common words, which would hurt retrieval and could change meaning. |
| POS tagging | Not needed by any representation used here. |
| Named entity recognition (spaCy) | General NER models do not recognise diseases or drugs; a biomedical NER (scispaCy) could be future work for highlighting entities. |
| Stemming | Kept as an ablation option; it competes with lemmatisation in notebook 04. |

## 6. Results (run on Colab, 2 December 2026)

Full table: [EVALUATION.md](EVALUATION.md), section 4. Raw files: `results/retrieval/`.

**Selected for the app: `bge-small-en-v1.5`, dense mode, with its query prefix.** Test Recall@1 0.664, Recall@5 0.856, MRR@10 0.748, 0.8 ms per query. Selected preprocessing for the sparse side: stopwords + medical abbreviations (no lemmatisation, no stemming); BM25 `k1` 0.9, `b` 0.9.

The best overall row was the weighted hybrid, but its tuned weight was alpha = 1.0, which means "dense only": it produces exactly the same ranking as bge-small, at almost twice the cost. The TP4 tie rule therefore picks bge-small alone. (The bootstrap win rate of 0% is not a defeat: two identical rankings never beat each other.)

**What the hypotheses became:**

| # | Hypothesis | Verdict | Evidence (test MRR@10) |
|---|---|---|---|
| 1 | BM25 beats TF-IDF | ✅ confirmed | 0.474 vs 0.351 (+35%) |
| 2 | Averaged static embeddings are weak; domain Word2Vec beats GloVe | ✅ confirmed | best Word2Vec 0.295 vs best GloVe 0.168, both below TF-IDF |
| 3 | Raw BERT vectors are far below retrieval-trained models | ✅ confirmed, strongly | 0.064: the worst method of all, below one-hot (0.227); bge-small is 12 times better |
| 4 | The bge query prefix helps | ✅ slightly | 0.748 vs 0.744; Recall@1 0.664 vs 0.653 |
| 5 | Hybrid beats both of its parts | ❌ refuted here | RRF 0.616 is below bge alone; the tuned weighted fusion puts all weight on dense |
| 6 | Medical abbreviation expansion helps | ✅ kept by the ablation | best variant = stopwords + abbreviations |

**Interpretation for the report:**
- The ranking follows the history of the field: one-hot < bag of words < TF-IDF < BM25 < retrieval-trained sentence embeddings. Each step adds information the previous one ignores (frequency, rarity, saturation and length, then meaning).
- Static embeddings averaged over long answers lose the topic: a 300-word answer about one disease averages into a generic "medical" vector. This is the same "loss of composition" TP3 observed on financial sentences.
- Raw BERT is the clearest lesson, matching TP3's FinBERT experiment: a contextual model is not a similarity model until it is trained for it. Mean-pooled BERT vectors are all very close to each other, so cosine similarity cannot separate documents.
- Hybrid fusion only helps when both retrievers are comparably strong and make different mistakes. Here BM25 (0.474) is much weaker than bge (0.748), so mixing it in mostly adds noise. On the app's own knowledge base, with real user questions full of abbreviations and drug names, BM25 might help more: `RETRIEVER_MODE=hybrid` stays available to test that.
- The biomedical PubMedBERT has the second-best Recall@5 (0.849) but a lower Recall@1: domain knowledge helps find the right area, retrieval training (bge) helps rank the exact answer first.

**Limitation:** MedQuAD questions are short and well written; real user questions are noisier and may be in French (multilingual-e5 reached 0.677, a reasonable option if French support becomes a goal).
