---
title: Cardiovascular risk factors and risk scores
source: CardioLLM team note (written by the project team, not an external reference)
url:
---

Cardiovascular diseases (CVDs), mainly heart attacks and strokes, are the leading cause of death worldwide. The World Health Organization estimated about 17.9 million CVD deaths in 2019.

Risk factors are usually split into two groups. Non-modifiable factors are age, sex and family history of early heart disease. Modifiable factors include high blood pressure, high LDL cholesterol, diabetes, smoking, overweight and obesity (especially abdominal fat), physical inactivity, an unhealthy diet high in salt, sugar and saturated fat, excessive alcohol, and chronic stress. Risk factors multiply each other: a smoker with high blood pressure and high cholesterol has a much higher risk than the sum of each factor alone.

Doctors estimate an individual's risk with validated calculators. In Europe, SCORE2 and SCORE2-OP estimate the 10-year risk of fatal and non-fatal heart attack and stroke from age, sex, smoking, systolic blood pressure and non-HDL cholesterol, adjusted for the patient's country risk region. In the United States, the Pooled Cohort Equations and the newer PREVENT equations serve a similar role. These scores guide decisions such as starting cholesterol-lowering treatment.

CardioLLM's risk model is different: it was trained on a public dataset where about half of the people have cardiovascular disease, so its score shows how a profile compares with that dataset. It is not a 10-year risk and must not replace a clinician's risk assessment. Its most useful output is the list of concrete, modifiable risk factors it finds.

Most cardiovascular events are linked to modifiable factors, so not smoking, being active (for example at least 150 minutes of moderate activity per week), eating a balanced diet, keeping a healthy weight and controlling blood pressure, cholesterol and blood sugar all substantially reduce risk.
