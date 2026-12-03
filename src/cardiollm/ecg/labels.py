"""ECG label set used by CardioLLM, with plain-language descriptions for the LLM.

The first five labels are the PTB-XL diagnostic superclasses. AFIB is a rhythm
label (atrial fibrillation) that we add on top, because the superclasses alone
do not capture arrhythmias and AFib is one of the most common findings people ask about.
"""

ECG_LABELS: list[str] = ["NORM", "MI", "STTC", "CD", "HYP", "AFIB"]

ECG_LABEL_DESCRIPTIONS: dict[str, str] = {
    "NORM": "Normal ECG: no major abnormality detected by the model.",
    "MI": "Myocardial infarction pattern: signs compatible with a current or previous heart attack (for example pathological Q waves).",
    "STTC": "ST/T-wave changes: changes in the repolarisation part of the ECG; they can relate to reduced blood flow (ischaemia), electrolyte imbalance, medication or other causes.",
    "CD": "Conduction disturbance: the electrical signal travels abnormally, for example a bundle branch block or an AV block.",
    "HYP": "Hypertrophy pattern: voltage changes suggesting thickened heart chamber walls, most often the left ventricle (LVH), commonly linked to long-standing high blood pressure.",
    "AFIB": "Atrial fibrillation: an irregular rhythm where the upper chambers quiver instead of contracting normally; it raises the risk of stroke.",
}
