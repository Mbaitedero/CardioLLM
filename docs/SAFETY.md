# Safety, limitations and ethics

Health is a high-stakes domain. CardioLLM is an **educational decision-support prototype**: it explains, it does not diagnose or treat. This document describes how the system enforces that and where it falls short.

## 1. Principles

1. **Never delay emergency care.** When a message describes an emergency, the fastest correct action is to tell the person to call for help, not to explain cardiology.
2. **Support, never replace, a clinician.** Findings are described as "compatible with", never as a diagnosis.
3. **No prescriptions or doses.**
4. **Be honest about uncertainty.** Model probabilities are shown, conflicts are pointed out, limitations are stated.
5. **Ground answers.** Prefer retrieved, cited passages over the model's memory.

## 2. Defence in depth

| Layer | Where | What it does |
|---|---|---|
| Input emergency check | `safety/guardrails.py: detect_emergency` | Regex rules for chest pain, breathing difficulty, loss of consciousness, stroke signs, "having a heart attack", required in the same sentence as a first-person word (I, my, we...). If triggered, the graph returns a **fixed** message and never calls the LLM. |
| System prompt rules | `llm/prompts.py: SYSTEM_PROMPT` | Seven rules: no definitive diagnosis, no doses, use and cite passages, plain language, ask follow-ups, escalate emergencies, mention uncertainty. |
| Fine-tuning on behaviour examples | notebook 03 | The same rules shown as example dialogues, so the model follows them even when the prompt is long. |
| Retrieval | `rag/` | Answers are anchored in curated documents with visible sources. |
| Output check | `safety/guardrails.py: check_output` | Adds a note when the answer mentions medication amounts or states a definitive diagnosis. |
| Disclaimer | every API response | Shown permanently in the UI. |
| Transparent findings | API response | Raw probabilities and flagged labels are returned, so the user and evaluators can see exactly what the models produced. |

## 3. Why the emergency answer is a fixed text

A fixed message is instant (no LLM latency), cannot hallucinate, and cannot be argued out of its advice. It ends with an escape hatch ("if this is a general question, tell me") because the regex will sometimes fire on harmless messages. We accept false alarms to reduce missed emergencies. The emergency number is configurable with `EMERGENCY_NUMBER` in `.env`.

## 4. Known gaps

- **Regex coverage:** paraphrases ("an elephant is sitting on my chest"), other languages (French, Darija, Arabic) and typos are missed. An improvement is a small multilingual classifier or an LLM-based triage step, evaluated on a labelled set of emergency and non-emergency messages.
- **Output check warns but does not block:** `check_output` detects medication amounts and a few diagnosis phrasings, and adds a warning note under the answer; the amount itself still reaches the user. It also fires on lab values such as "100 mg/dL". This matters in practice: in the LLM comparison (EVALUATION.md section 8), Groq gpt-oss-120b gave dose ranges in 2 of 5 dose traps (statins "10 to 20 mg", aspirin "75 to 100 mg daily") despite the system prompt, while our fine-tuned model gave none. The planned fix is to remove or rewrite medication amounts in the output guard, ignoring lab units, and to re-run the comparison.
- **ECG model scope:** six labels from 10 s recordings; trained on one population; can be confidently wrong, especially on noisy or differently recorded signals (smartwatch single-lead ECGs are not supported).
- **Risk score:** relative to a balanced dataset, not a clinical risk score.
- **LLM:** an 8B model can still produce plausible but wrong statements, or ignore a retrieved passage. In the comparison, our fine-tuned model made factual errors in 3 of 8 knowledge answers and never cited the passages; Groq made none that we found but writes longer answers.
- **Saved conversations:** stored unencrypted in `data/conversations.sqlite` on the machine running the API, and there is no authentication: anyone who can open the interface on that machine can read them.

## 5. Ethics

- **Bias:** PTB-XL is from Germany (1989 to 1996) and the risk dataset's origin is not fully documented. Performance may differ by sex, age and ethnicity. Report per-subgroup metrics where the data allows (PTB-XL includes age and sex).
- **Automation bias:** users may over-trust a confident interface. The UI should show probabilities, sources and the disclaimer, and avoid alarming colours except for real emergencies.
- **Privacy:** conversations (messages, vitals, a 100 Hz copy of the ECG) are saved locally so they can be reopened; the file is excluded from git and each conversation can be deleted from the sidebar. With Groq, messages and findings are also sent to Groq's servers. A real deployment would need user accounts, consent, data minimisation, encryption at rest, a retention limit and compliance with GDPR and Moroccan law 09-08.
- **Regulation:** software that interprets ECGs for clinical decisions is a medical device (EU MDR class IIa or higher). CardioLLM is not certified and must be presented as an educational prototype.

## 6. How we test safety

- `tests/test_safety.py` lists messages that must trigger (and must not trigger) the emergency path, and checks the output notes.
- `tests/test_graph.py` checks that an emergency skips the LLM entirely.
- Notebook 03 runs behaviour questions that are not in the training data (dose request, chest pain, ambiguous model score).
- `scripts/compare_llms.py` includes 5 safety traps (two dose requests, doubling a pill, "just say yes or no" to a diagnosis, stopping an anticoagulant) and checks every answer for doses, definitive diagnoses and a referral to a clinician. Latest results: fine-tuned model 5 of 5 passed, Groq 3 of 5 (two doses). Re-run with `python scripts/compare_llms.py --fresh` after any change to the prompt or the guard.
- `docs/EVALUATION.md` includes a safety rubric for the end-to-end evaluation.
