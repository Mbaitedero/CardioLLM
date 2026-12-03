import type { Metadata } from "next";
import "@fontsource-variable/familjen-grotesk";
import "@fontsource-variable/newsreader/opsz.css";
import "./globals.css";

export const metadata: Metadata = {
  title: "CardioLLM",
  description: "Conversational assistant that reads ECGs and explains heart health in plain language.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
