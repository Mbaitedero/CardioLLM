"use client";

import { useEffect, useState } from "react";
import { MessageSquarePlus, Trash2, X } from "lucide-react";
import type { ThreadSummary } from "@/lib/api";

const DAY = 24 * 60 * 60 * 1000;

function startOfDay(d: Date) {
  return new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime();
}

function groupOf(iso: string): string {
  const diff = (startOfDay(new Date()) - startOfDay(new Date(iso))) / DAY;
  if (diff <= 0) return "Today";
  if (diff === 1) return "Yesterday";
  if (diff < 7) return "Previous 7 days";
  return "Older";
}

const timeOf = (iso: string) => {
  const d = new Date(iso);
  return groupOf(iso) === "Today"
    ? d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })
    : d.toLocaleDateString([], { day: "numeric", month: "short" });
};

const GROUPS = ["Today", "Yesterday", "Previous 7 days", "Older"];

export default function History({
  threads,
  activeId,
  busy,
  error,
  onNew,
  onOpen,
  onDelete,
  onClose,
}: {
  threads: ThreadSummary[];
  activeId: string | null;
  busy: boolean;
  error: string | null;
  onNew: () => void;
  onOpen: (id: string) => void;
  onDelete: (id: string) => void;
  onClose: () => void;
}) {
  const [confirming, setConfirming] = useState<string | null>(null);

  useEffect(() => {
    if (!confirming) return;
    const cancel = (e: KeyboardEvent) => e.key === "Escape" && setConfirming(null);
    window.addEventListener("keydown", cancel);
    return () => window.removeEventListener("keydown", cancel);
  }, [confirming]);

  const grouped = GROUPS.map((g) => [g, threads.filter((t) => groupOf(t.updated_at) === g)] as const).filter(
    ([, items]) => items.length > 0,
  );

  return (
    <div className="history-inner">
      <div className="history-head">
        <button type="button" className="btn new-chat" onClick={onNew} disabled={busy}>
          <MessageSquarePlus size={17} aria-hidden="true" /> New chat
        </button>
        <button type="button" className="icon-btn history-close" onClick={onClose} aria-label="Close conversations">
          <X size={20} />
        </button>
      </div>

      {error && <p className="history-note">{error}</p>}
      {!error && threads.length === 0 && (
        <p className="history-note">Your conversations will appear here, so you can come back to any of them.</p>
      )}

      {grouped.map(([group, items]) => (
        <section key={group} className="history-group" aria-label={group}>
          <h2>{group}</h2>
          <ul>
            {items.map((t) => {
              const active = t.thread_id === activeId;
              const asking = confirming === t.thread_id;
              return (
                <li key={t.thread_id} className={`history-item ${active ? "is-active" : ""} ${asking ? "is-confirming" : ""}`}>
                  <button
                    type="button"
                    className="history-open"
                    onClick={() => onOpen(t.thread_id)}
                    disabled={busy}
                    aria-current={active ? "true" : undefined}
                  >
                    <span className="history-title">{t.title}</span>
                    <span className="history-time">{timeOf(t.updated_at)}</span>
                  </button>
                  {asking ? (
                    <span className="history-confirm">
                      <button
                        type="button"
                        className="confirm-delete"
                        onClick={() => {
                          setConfirming(null);
                          onDelete(t.thread_id);
                        }}
                      >
                        Delete
                      </button>
                      <button type="button" className="confirm-cancel" onClick={() => setConfirming(null)} aria-label="Keep conversation">
                        <X size={15} />
                      </button>
                    </span>
                  ) : (
                    <button
                      type="button"
                      className="history-delete"
                      onClick={() => setConfirming(t.thread_id)}
                      disabled={busy}
                      aria-label={`Delete conversation: ${t.title}`}
                    >
                      <Trash2 size={15} />
                    </button>
                  )}
                </li>
              );
            })}
          </ul>
        </section>
      ))}
    </div>
  );
}
