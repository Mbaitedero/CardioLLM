"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { BeatGlyph } from "./MonitorLoader";

const SECTIONS = [
  { id: "top", label: "Home" },
  { id: "about", label: "About" },
];

/** Fixed bar of the landing page: turns solid once you scroll, and marks the section on screen. */
export default function LandingNav() {
  const [scrolled, setScrolled] = useState(false);
  const [active, setActive] = useState("top");

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 24);
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });

    const observer = new IntersectionObserver(
      (entries) => {
        for (const e of entries) if (e.isIntersecting) setActive(e.target.id);
      },
      { rootMargin: "-45% 0px -50% 0px" },
    );
    SECTIONS.forEach((s) => {
      const el = document.getElementById(s.id);
      if (el) observer.observe(el);
    });
    return () => {
      window.removeEventListener("scroll", onScroll);
      observer.disconnect();
    };
  }, []);

  return (
    <header className={`landing-nav ${scrolled ? "is-solid" : ""}`}>
      <a href="#top" className="landing-brand" aria-label="CardioLLM, back to top">
        <BeatGlyph className="landing-glyph" />
        <span>CardioLLM</span>
      </a>
      <nav aria-label="Page sections">
        <ul>
          {SECTIONS.map((s) => (
            <li key={s.id}>
              <a href={`#${s.id}`} aria-current={active === s.id ? "location" : undefined}>
                {s.label}
              </a>
            </li>
          ))}
        </ul>
      </nav>
      <Link href="/chat" className="landing-nav-cta">
        Open the chat
      </Link>
    </header>
  );
}
