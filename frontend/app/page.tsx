import Image from "next/image";
import Link from "next/link";
import "@fontsource-variable/big-shoulders/opsz.css";
import "@fontsource-variable/atkinson-hyperlegible-next";
import LandingNav from "@/components/LandingNav";
import "./landing.css";

// Landing page with two sections, Home (#top) and About (#about). The chat lives at /chat.
export default function Landing() {
  return (
    <div className="landing">
      <LandingNav />

      <main>
        <section id="top" className="landing-hero" aria-labelledby="hero-title">
          <div className="landing-art">
            <Image
              src="/landing-hero.webp"
              alt="A glowing heart crossed by an ECG trace, fed by a stream of chat messages"
              fill
              priority
              sizes="100vw"
            />
          </div>
          <div className="landing-hero-text">
            <h1 id="hero-title">
              <span>Ask about</span> <span>your heart, or</span> <span>show it an ECG.</span>
            </h1>
            <p className="landing-lead">
              CardioLLM reads 12-lead ECGs, estimates your cardiovascular risk from a few vitals, and explains both in
              plain language, with the sources behind every answer.
            </p>
            <div className="landing-actions">
              <Link href="/chat" className="landing-cta">
                Start a conversation
              </Link>
              <a href="#about" className="landing-more">
                How it works
              </a>
            </div>
          </div>
        </section>

        <section id="about" className="landing-about" aria-labelledby="about-title">
          <div className="about-intro">
            <h2 id="about-title">A heart-health assistant that shows its work.</h2>
            <p>
              CardioLLM is our NLP course project at ENSAF, Fès. It combines two medical models with a language model, so a
              question about your heart can be answered with your own ECG and vitals in view, and with every claim traced
              back to a source you can open.
            </p>
          </div>

          <div className="about-block">
            <h3>How a question is answered</h3>
            <ol className="about-steps">
              <li>
                <strong>You ask.</strong> Type a question, and if you want, attach a 12-lead ECG file or enter a few vitals
                such as age, blood pressure and cholesterol.
              </li>
              <li>
                <strong>Two models read your data.</strong> A neural network trained on about 17,000 hospital ECGs looks for
                six findings, from a normal trace to atrial fibrillation. A second model turns your vitals into a calibrated
                risk score.
              </li>
              <li>
                <strong>It looks things up.</strong> A semantic search finds the most relevant pages among 50 MedlinePlus
                topics from the U.S. National Library of Medicine.
              </li>
              <li>
                <strong>It answers, carefully.</strong> A language model writes the reply in plain words and cites its
                sources. Safety rules sit around it: emergencies are sent to emergency services, and it never gives doses or a
                diagnosis.
              </li>
            </ol>
          </div>

          <div className="about-block">
            <h3>Measured on data the models never saw</h3>
            <dl className="about-results">
              <div>
                <dt>ECG findings</dt>
                <dd>
                  <span className="about-num">0.93</span> AUROC across six findings on the PTB-XL test fold
                </dd>
              </div>
              <div>
                <dt>Risk score</dt>
                <dd>
                  <span className="about-num">0.80</span> AUROC, with probabilities that match observed rates
                </dd>
              </div>
              <div>
                <dt>Knowledge search</dt>
                <dd>
                  <span className="about-num">86%</span> of test questions find the right document in the top five (MedQuAD benchmark)
                </dd>
              </div>
            </dl>
          </div>

          <div className="about-split">
            <div className="about-block">
              <h3>Built on open data</h3>
              <ul className="about-list">
                <li>
                  <a href="https://physionet.org/content/ptb-xl/" target="_blank" rel="noreferrer">
                    PTB-XL
                  </a>
                  , 21,799 clinical ECGs labelled by cardiologists
                </li>
                <li>
                  <a href="https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset" target="_blank" rel="noreferrer">
                    Cardiovascular Disease dataset
                  </a>
                  , 70,000 patient records
                </li>
                <li>
                  <a href="https://github.com/abachaa/MedQuAD" target="_blank" rel="noreferrer">
                    MedQuAD
                  </a>{" "}
                  and{" "}
                  <a href="https://medlineplus.gov/" target="_blank" rel="noreferrer">
                    MedlinePlus
                  </a>
                  , NIH health information
                </li>
              </ul>
            </div>
            <div className="about-block">
              <h3>What it is not</h3>
              <p>
                An educational project, not a medical device. Its models can be wrong, and it cannot replace a doctor. If you
                have chest pain, trouble breathing or fainting, call your local emergency number now.
              </p>
            </div>
          </div>

          <div className="about-end">
            <Link href="/chat" className="landing-cta">
              Start a conversation
            </Link>
          </div>
        </section>
      </main>

      <footer className="landing-footer">
        <span>CardioLLM, ENSAF NLP project, 2026.</span>
        <span>Educational use only. Not a medical device.</span>
      </footer>
    </div>
  );
}
