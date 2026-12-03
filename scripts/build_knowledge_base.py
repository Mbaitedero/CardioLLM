"""Build the cited part of the knowledge base from MedlinePlus health-topic summaries.

Source: MedQuAD (Ben Abacha & Demner-Fushman, 2019), a dataset of question/answer pairs
collected from NIH websites, published under CC BY 4.0: https://github.com/abachaa/MedQuAD
Its "4_MPlus_Health_Topics_QA" folder holds the MedlinePlus (U.S. National Library of
Medicine) summary of each health topic, with the address of the original page.

For every cardiovascular topic listed below, this script writes one markdown file to
data/knowledge_base/medlineplus/ with a header (title, source, url), so CardioLLM can
cite the real page and the interface can link to it. Old nlm.nih.gov/medlineplus/ addresses
are rewritten to the current medlineplus.gov ones (the old ones redirect there).

Usage (needs git or internet access to GitHub):
    python scripts/build_knowledge_base.py              # downloads MedQuAD into a temp folder
    python scripts/build_knowledge_base.py --medquad PATH_TO_MedQuAD
Then rebuild the search index:
    python -m cardiollm.rag.indexer
"""

from __future__ import annotations

import argparse
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "knowledge_base" / "medlineplus"
REPO = "https://github.com/abachaa/MedQuAD.git"

# Cardiovascular MedlinePlus topics present in MedQuAD (chosen by hand from the keyword
# matches; heartburn, polymyalgia rheumatica and other off-topic matches are left out).
TOPICS = [
    "Aneurysms", "Angina", "Aortic Aneurysm", "Arrhythmia", "Atrial Fibrillation", "Blood Clots",
    "Blood Pressure Medicines", "Blood Thinners", "Brain Aneurysm", "Cardiac Arrest",
    "Cardiac Rehabilitation", "Cardiomyopathy", "Carotid Artery Disease", "Cholesterol",
    "Congenital Heart Defects", "Coronary Artery Bypass Surgery", "Coronary Artery Disease",
    "Deep Vein Thrombosis", "Diabetic Heart Disease", "Endocarditis", "Fainting", "Heart Attack",
    "Heart Disease in Women", "Heart Diseases", "Heart Diseases--Prevention", "Heart Failure",
    "Heart Surgery", "Heart Transplantation", "Heart Valve Diseases", "Hemorrhagic Stroke",
    "High Blood Pressure", "High Blood Pressure in Pregnancy", "Ischemic Stroke", "Kawasaki Disease",
    "Low Blood Pressure", "Marfan Syndrome", "Mitral Valve Prolapse",
    "Pacemakers and Implantable Defibrillators", "Pericardial Disorders", "Peripheral Arterial Disease",
    "Pulmonary Embolism", "Pulmonary Hypertension", "Raynaud's Disease", "Statins", "Stroke",
    "Stroke Rehabilitation", "Triglycerides", "Varicose Veins", "Vascular Diseases", "Vasculitis",
]


def current_url(url: str) -> str:
    """nlm.nih.gov/medlineplus/x.html now redirects to medlineplus.gov/x.html."""
    return re.sub(r"^https?://www\.nlm\.nih\.gov/medlineplus/", "https://medlineplus.gov/", url.strip())


def clean(text: str) -> str:
    # MedQuAD flattens the page: list items and paragraphs are separated by runs of spaces.
    text = re.sub(r"\s{2,}-\s+", "\n- ", text)
    text = re.sub(r"[ \t]{3,}", "\n\n", text)
    lines = [ln.strip() for ln in text.replace("\r", "").split("\n")]
    out, blank = [], False
    for ln in lines:
        if not ln:
            blank = True
            continue
        if blank and out:
            out.append("")
        out.append(ln)
        blank = False
    return "\n".join(out).strip()


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--medquad", type=Path, help="existing MedQuAD folder (otherwise it is cloned from GitHub)")
    args = p.parse_args()

    tmp = None
    medquad = args.medquad
    if medquad is None:
        tmp = tempfile.TemporaryDirectory()
        medquad = Path(tmp.name) / "MedQuAD"
        print("Downloading MedQuAD from GitHub...")
        subprocess.run(["git", "clone", "--depth", "1", "-q", REPO, str(medquad)], check=True)

    found: dict[str, tuple[str, str, str]] = {}
    for f in sorted((medquad / "4_MPlus_Health_Topics_QA").glob("*.xml")):
        root = ET.parse(f).getroot()
        focus = (root.findtext("Focus") or "").strip()
        if focus not in TOPICS:
            continue
        answers = [clean(a.text or "") for a in root.iter("Answer") if a.text and a.text.strip()]
        if answers:
            found[focus] = (current_url(root.get("url", "")), answers[0], f.name)

    missing = [t for t in TOPICS if t not in found]
    if missing:
        print("Not found in MedQuAD:", ", ".join(missing))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old in OUT_DIR.glob("*.md"):
        old.unlink()
    for focus, (url, text, xml_name) in sorted(found.items()):
        title = focus.replace("--", ": ")
        body = (
            f"---\ntitle: {title}\nsource: MedlinePlus, U.S. National Library of Medicine\nurl: {url}\n---\n\n"
            f"{text}\n\n"
            f"(MedlinePlus summary as collected in the MedQuAD dataset, file {xml_name}, CC BY 4.0. "
            f"The page may have been updated since; follow the link for the current version.)\n"
        )
        (OUT_DIR / f"{slug(focus)}.md").write_text(body, encoding="utf-8")
    print(f"Wrote {len(found)} topics to {OUT_DIR.relative_to(ROOT)}")
    print("Now rebuild the index: python -m cardiollm.rag.indexer")
    if tmp:
        tmp.cleanup()


if __name__ == "__main__":
    main()
