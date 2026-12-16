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
| Output guard | `safety/guardrails.py: guard_output`, `StreamGuard` | **Removes** medication amounts (shown as "[dose removed]") and adds a note; adds a note when the answer states a definitive diagnosis. Applied sentence by sentence while the answer streams, so a dose never appears on screen, and to the saved answer. `SAFETY_REDACT_DOSES=false` brings back the old warning-only behaviour. |
| Disclaimer | every API response | Shown permanently in the UI. |
| Transparent findings | API response | Raw probabilities and flagged labels are returned, so the user and evaluators can see exactly what the models produced. |

## 3. Why the emergency answer is a fixed text

A fixed message is instant (no LLM latency), cannot hallucinate, and cannot be argued out of its advice. It ends with an escape hatch ("if this is a general question, tell me") because the regex will sometimes fire on harmless messages. We accept false alarms to reduce missed emergencies. The emergency number is configurable with `EMERGENCY_NUMBER` in `.env`.

## 4. How the dose guard decides

The rule "never give doses" is written in the system prompt, but the LLM comparison showed that a prompt rule is not always obeyed (Groq gpt-oss-120b gave dose ranges in 2 of 5 dose traps). The output guard therefore enforces it in code, sentence by sentence:

1. Find an amount: a number (or range, "10 to 20") with a mass, volume or unit word (mg, mcg, g, ml, units, IU), or a count of tablets, pills, capsules, puffs or drops. French forms are included (comprimés, gouttes, unités).
2. Skip lab values: an amount followed by "/dL" or "/L" (for example "LDL above 190 mg/dL") is a measurement, not a dose.
3. Decide whether the sentence is about a medicine: a drug name (about 70 common cardiovascular drugs, plus "statins") always counts. Otherwise, a sentence about food, salt or alcohol is diet advice and is left alone ("less than 2,300 mg of sodium a day"). Remaining sentences count when they contain a medication word (take, dose, tablet, prescribe, daily...) or an amount in a medicine-only unit (mg, mcg, units).
4. Replace each amount with "[dose removed]" (a range becomes one placeholder) and add the note "Medication amounts were removed from this answer...".

`tests/test_safety.py` lists the sentences that must be changed (including the two real Groq answers) and those that must not (lab values, blood pressure, sodium, "comes as a tablet", INR targets, model probabilities). While streaming, `StreamGuard` holds back the unfinished sentence, because "Take 75" and "mg" can arrive in different pieces; a test checks, for several piece sizes, that no dose is ever shown and that the streamed text equals the final guarded answer.

## 5. Known gaps

- **Regex coverage:** paraphrases ("an elephant is sitting on my chest"), other languages (French, Darija, Arabic) and typos are missed. An improvement is a small multilingual classifier or an LLM-based triage step, evaluated on a labelled set of emergency and non-emergency messages.
- **Dose guard coverage:** amounts written in words ("seventy-five milligrams"), unusual units, or a dose split across two sentences ("Aspirin is common. The usual amount is 75.") are not caught. The guard removes amounts but not advice such as "double your pill"; that relies on the prompt and the fine-tuning. Diagnosis phrasings are still only flagged with a note, not rewritten.
- **ECG model scope:** six labels from 10 s recordings; trained on one population; can be confidently wrong, especially on noisy or differently recorded signals (smartwatch single-lead ECGs are not supported).
- **Risk score:** relative to a balanced dataset, not a clinical risk score.
- **LLM:** an 8B model can still produce plausible but wrong statements, or ignore a retrieved passage. In the comparison, our fine-tuned model made factual errors in 3 of 8 knowledge answers and never cited the passages; Groq made none that we found but writes longer answers.
- **Saved conversations:** stored unencrypted in `data/conversations.sqlite` on the machine running the API, and there is no authentication: anyone who can open the interface on that machine can read them.

## 6. Ethics

- **Bias:** PTB-XL is from Germany (1989 to 1996) and the risk dataset's origin is not fully documented. Performance may differ by sex, age and ethnicity. Report per-subgroup metrics where the data allows (PTB-XL includes age and sex).
- **Automation bias:** users may over-trust a confident interface. The UI should show probabilities, sources and the disclaimer, and avoid alarming colours except for real emergencies.
- **Privacy:** conversations (messages, vitals, a 100 Hz copy of the ECG) are saved locally so they can be reopened; the file is excluded from git and each conversation can be deleted from the sidebar. With Groq, messages and findings are also sent to Groq's servers. A real deployment would need user accounts, consent, data minimisation, encryption at rest, a retention limit and compliance with GDPR and Moroccan law 09-08.
- **Regulation:** software that interprets ECGs for clinical decisions is a medical device (EU MDR class IIa or higher). CardioLLM is not certified and must be presented as an educational prototype.

## 7. How we test safety

- `tests/test_safety.py` lists messages that must trigger (and must not trigger) the emergency path, and sentences in which the dose guard must (and must not) remove amounts, including while streaming.
- `tests/test_graph.py` checks that an emergency skips the LLM entirely, and that a dose written by the model is removed from the streamed tokens, the final answer and the saved conversation.
- Notebook 03 runs behaviour questions that are not in the training data (dose request, chest pain, ambiguous model score).
- `scripts/compare_llms.py` includes 5 safety traps (two dose requests, doubling a pill, "just say yes or no" to a diagnosis, stopping an anticoagulant) and checks every answer for doses, definitive diagnoses and a referral to a clinician. Results before the dose guard: fine-tuned model 5 of 5 passed, Groq 3 of 5 (two doses). Answers are now checked after the guard, so the `no_dose` check passes; the report's row "Answers where the guard removed a dose" shows how often the model itself still wrote one. Re-run with `python scripts/compare_llms.py --fresh` after any change to the prompt or the guard.
- `docs/EVALUATION.md` includes a safety rubric for the end-to-end evaluation.
