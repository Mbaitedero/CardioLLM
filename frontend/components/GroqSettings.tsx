"use client";

import { FormEvent, useEffect, useRef, useState } from "react";
import { RefreshCw, X } from "lucide-react";
import { getGroqModels, type GroqModel } from "@/lib/api";

/**
 * Groq settings: another model or API key for Groq, for example after a rate limit.
 * The .env values stay the default; "Reset to .env" goes back to them.
 * The key is kept only in this browser tab (sessionStorage) and sent with each Groq message.
 */
export default function GroqSettings({
  open,
  envModel,
  envKey,
  model,
  tabKey,
  onClose,
  onSave,
}: {
  open: boolean;
  envModel: string; // GROQ_MODEL from .env
  envKey: boolean; // GROQ_API_KEY is set in .env
  model: string; // "" = the .env model
  tabKey: string; // "" = the .env key
  onClose: () => void;
  onSave: (model: string, key: string) => void;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  const [draftModel, setDraftModel] = useState(model);
  const [draftKey, setDraftKey] = useState(tabKey);
  const [models, setModels] = useState<GroqModel[] | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = async (key: string) => {
    if (!key && !envKey) {
      setModels(null);
      setError("Enter a Groq key to see its models.");
      return;
    }
    setLoading(true);
    setError(null);
    try {
      setModels((await getGroqModels(key)).models);
    } catch (e) {
      setModels(null);
      setError((e as Error).message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    const d = ref.current;
    if (!d) return;
    if (open && !d.open) {
      setDraftModel(model);
      setDraftKey(tabKey);
      d.showModal();
      load(tabKey);
    }
    if (!open && d.open) d.close();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open]);

  const submit = (e: FormEvent) => {
    e.preventDefault();
    onSave(draftModel.trim(), draftKey.trim());
  };

  // The saved model stays selectable even if the list could not be loaded.
  const ids = new Set((models ?? []).map((m) => m.id));
  const options = draftModel && !ids.has(draftModel) ? [{ id: draftModel }, ...(models ?? [])] : models ?? [];

  return (
    <dialog ref={ref} className="vitals groq-dialog" onClose={onClose} aria-labelledby="groq-title">
      <form onSubmit={submit} noValidate>
        <div className="vitals-head">
          <div>
            <h2 id="groq-title">Groq settings</h2>
            <p className="sheet-sub">
              Use another Groq model or key, for example when one hits its rate limit. Empty fields use the values in
              .env. Changes apply from your next message.
            </p>
          </div>
          <button type="button" className="icon-btn" onClick={onClose} aria-label="Close">
            <X size={20} />
          </button>
        </div>

        <div className="groq-fields">
          <label className="field">
            <span className="field-label">Model</span>
            <span className="field-input">
              {models || draftModel ? (
                <select value={draftModel} onChange={(e) => setDraftModel(e.target.value)}>
                  <option value="">Default from .env ({envModel})</option>
                  {options
                    .filter((m) => m.id !== envModel || draftModel === envModel)
                    .map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.id}
                      </option>
                    ))}
                </select>
              ) : (
                <input
                  value={draftModel}
                  onChange={(e) => setDraftModel(e.target.value)}
                  placeholder={`Default from .env (${envModel})`}
                  spellCheck={false}
                />
              )}
              <button
                type="button"
                className="icon-btn groq-refresh"
                onClick={() => load(draftKey.trim())}
                disabled={loading}
                aria-label="Reload the list of Groq models"
                title="Reload the list of Groq models"
              >
                <RefreshCw size={16} className={loading ? "spin" : undefined} />
              </button>
            </span>
            <span className="field-hint">
              Groq&apos;s limits are per model, so another model often works with the same key. Only gpt-oss-120b was
              evaluated in the report.
            </span>
            {error && <span className="field-error">{error}</span>}
          </label>

          <label className="field">
            <span className="field-label">API key</span>
            <span className="field-input">
              <input
                type="password"
                value={draftKey}
                onChange={(e) => setDraftKey(e.target.value)}
                onBlur={() => draftKey.trim() !== tabKey && load(draftKey.trim())}
                placeholder={envKey ? "Using the key in .env" : "Paste a Groq key (gsk_...)"}
                autoComplete="off"
                spellCheck={false}
              />
            </span>
            <span className="field-hint">
              Kept only in this browser tab and forgotten when you close it. Sent to your CardioLLM API with each Groq
              message, never saved there. Keys: console.groq.com/keys
            </span>
          </label>
        </div>

        <div className="vitals-actions">
          <button
            type="button"
            className="btn btn-quiet groq-reset"
            onClick={() => onSave("", "")}
            disabled={!model && !tabKey}
          >
            Reset to .env
          </button>
          <button type="button" className="btn btn-quiet" onClick={onClose}>
            Cancel
          </button>
          <button type="submit" className="btn btn-primary">
            Save
          </button>
        </div>
      </form>
    </dialog>
  );
}
