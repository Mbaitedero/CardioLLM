---
title: ECG basics and the findings CardioLLM can detect
source: CardioLLM team note (written by the project team, not an external reference)
url:
---

An electrocardiogram (ECG) records the electrical activity of the heart through electrodes placed on the skin. A standard ECG has 12 leads: six limb leads (I, II, III, aVR, aVL, aVF) that look at the heart in the vertical plane, and six chest leads (V1 to V6) that look at it in the horizontal plane. A resting recording usually lasts 10 seconds.

Each heartbeat produces characteristic waves. The P wave reflects contraction of the upper chambers (atria). The QRS complex reflects activation of the lower chambers (ventricles). The T wave reflects their recovery (repolarisation). The ST segment, between QRS and T, is closely examined because changes there can signal reduced blood supply to the heart muscle.

CardioLLM's ECG model was trained on the PTB-XL dataset and reports six possible findings. NORM means no major abnormality was detected. MI means a pattern compatible with a current or previous heart attack, such as pathological Q waves or ST changes. STTC means ST segment or T wave changes, which can come from ischaemia but also from electrolyte imbalance, medication, or other causes. CD means a conduction disturbance, for example a bundle branch block or atrioventricular (AV) block, where the electrical signal travels abnormally. HYP means a hypertrophy pattern, voltage changes suggesting thickened heart walls, most often of the left ventricle, frequently linked to long-standing high blood pressure. AFIB means atrial fibrillation, an irregular rhythm.

An ECG is one test among many. The same ECG pattern can have several explanations, and a normal resting ECG does not exclude heart disease. A clinician interprets the ECG together with symptoms, examination, history and other tests such as blood tests (for example troponin) or an echocardiogram. Automated ECG interpretation, including CardioLLM's, can be wrong and must be confirmed by a professional.
