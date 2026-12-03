// Plain-language names for the ECG model's labels (same order as src/cardiollm/ecg/labels.py).
export const ECG_LABELS: { code: string; name: string; hint: string }[] = [
  { code: "NORM", name: "Normal ECG", hint: "No major abnormality detected" },
  { code: "MI", name: "Heart attack pattern", hint: "Signs of a current or past myocardial infarction" },
  { code: "STTC", name: "ST/T changes", hint: "Changes in the recovery phase of each beat" },
  { code: "CD", name: "Conduction disturbance", hint: "The electrical signal travels abnormally" },
  { code: "HYP", name: "Hypertrophy", hint: "Thickened heart wall pattern" },
  { code: "AFIB", name: "Atrial fibrillation", hint: "Irregular rhythm of the upper chambers" },
];

export const labelName = (code: string) => ECG_LABELS.find((l) => l.code === code)?.name ?? code;

export const LEVEL_TEXT: Record<string, string> = {
  normal: "Normal",
  above_normal: "Above normal",
  well_above_normal: "Well above normal",
};
