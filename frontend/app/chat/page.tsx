import type { Metadata } from "next";
import CardioApp from "@/components/CardioApp";

export const metadata: Metadata = { title: "Chat | CardioLLM" };

export default function ChatPage() {
  return <CardioApp />;
}
