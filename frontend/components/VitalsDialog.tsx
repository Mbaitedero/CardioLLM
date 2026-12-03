"use client";

import { FormEvent, useEffect, useRef, useState } from "react";
import { X } from "lucide-react";
import type { Level, Vitals } from "@/lib/api";
import { LEVEL_TEXT } from "@/lib/labels";

const RANGES = {
  age: [18, 110, "Age"],
  height_cm: [120, 220, "Height"],
  weight_kg: [30, 250, "Weight"],
  systolic_bp: [70, 260, "Systolic pressure"],
  diastolic_bp: [40, 160, "Diastolic pressure"],
} as const;
type NumField = keyof typeof RANGES;

const EMPTY = { age: "", height_cm: "", weight_kg: "", systolic_bp: "", diastolic_bp: "" };

function Segmented<T extends string>({
  name,
  value,
  options,
  onChange,
}: {
  name: string;
  value: T;
  options: { value: T; label: string }[];
  onChange: (v: T) => void;
}) {
  return (
    <div className="segmented" role="radiogroup" aria-label={name}>
      {options.map((o) => (
        <label key={o.value} className={value === o.value ? "is-on" : undefined}>
          <input type="radio" name={name} value={o.value} checked={value === o.value} onChange={() => onChange(o.value)} />
          {o.label}
        </label>
      ))}
    </div>
  );
}

const levels = (["normal", "above_normal", "well_above_normal"] as Level[]).map((v) => ({ value: v, label: LEVEL_TEXT[v] }));

export default function VitalsDialog({
  open,
  initial,
  onClose,
  onSave,
}: {
  open: boolean;
  initial: Vitals | null;
  onClose: () => void;
  onSave: (v: Vitals) => void;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  const [nums, setNums] = useState<Record<NumField, string>>(EMPTY);
  const [sex, setSex] = useState<"female" | "male">("female");
  const [cholesterol, setCholesterol] = useState<Level>("normal");
  const [glucose, setGlucose] = useState<Level>("normal");
  const [smoker, setSmoker] = useState(false);
  const [alcohol, setAlcohol] = useState(false);
  const [active, setActive] = useState(true);
  const [errors, setErrors] = useState<Partial<Record<NumField, string>>>({});

  useEffect(() => {
    const d = ref.current;
    if (!d) return;
    if (open && !d.open) {
      if (initial) {
        setNums({
          age: String(initial.age),
          height_cm: String(initial.height_cm),
          weight_kg: String(initial.weight_kg),
          systolic_bp: String(initial.systolic_bp),
          diastolic_bp: String(initial.diastolic_bp),
        });
        setSex(initial.sex);
        setCholesterol(initial.cholesterol);
        setGlucose(initial.glucose);
        setSmoker(initial.smoker);
        setAlcohol(initial.alcohol);
        setActive(initial.physically_active);
      }
      setErrors({});
      d.showModal();
    }
    if (!open && d.open) d.close();
  }, [open, initial]);

  const submit = (e: FormEvent) => {
    e.preventDefault();
    const errs: Partial<Record<NumField, string>> = {};
    const values = {} as Record<NumField, number>;
    (Object.keys(RANGES) as NumField[]).forEach((k) => {
      const [min, max, label] = RANGES[k];
      const v = Number(nums[k]);
      if (nums[k].trim() === "" || Number.isNaN(v)) errs[k] = `Enter your ${label.toLowerCase()}.`;
      else if (v < min || v > max) errs[k] = `${label} must be between ${min} and ${max}.`;
      values[k] = v;
    });
    if (!errs.systolic_bp && !errs.diastolic_bp && values.diastolic_bp >= values.systolic_bp)
      errs.diastolic_bp = "The lower number must be smaller than the upper one.";
    setErrors(errs);
    if (Object.keys(errs).length) return;
    onSave({
      age: Math.round(values.age),
      sex,
      height_cm: values.height_cm,
      weight_kg: values.weight_kg,
      systolic_bp: Math.round(values.systolic_bp),
      diastolic_bp: Math.round(values.diastolic_bp),
      cholesterol,
      glucose,
      smoker,
      alcohol,
      physically_active: active,
    });
  };

  const field = (k: NumField, label: string, unit: string) => (
    <label className={errors[k] ? "field has-error" : "field"}>
      <span className="field-label">{label}</span>
      <span className="field-input">
        <input
          inputMode="decimal"
          value={nums[k]}
          onChange={(e) => {
            setNums({ ...nums, [k]: e.target.value });
            if (errors[k]) setErrors({ ...errors, [k]: undefined });
          }}
          aria-invalid={!!errors[k]}
        />
        <span className="unit">{unit}</span>
      </span>
      {errors[k] && <span className="field-error">{errors[k]}</span>}
    </label>
  );

  return (
    <dialog ref={ref} className="vitals" onClose={onClose} aria-labelledby="vitals-title">
      <form onSubmit={submit} noValidate>
        <div className="vitals-head">
          <div>
            <h2 id="vitals-title">Your vitals</h2>
            <p className="sheet-sub">Used for the risk profile. Saved with this conversation on the computer running CardioLLM; delete the chat to remove them.</p>
          </div>
          <button type="button" className="icon-btn" onClick={onClose} aria-label="Close">
            <X size={20} />
          </button>
        </div>

        <div className="vitals-grid">
          {field("age", "Age", "years")}
          <div className="field">
            <span className="field-label">Sex</span>
            <Segmented name="Sex" value={sex} onChange={setSex} options={[{ value: "female", label: "Female" }, { value: "male", label: "Male" }]} />
          </div>
          {field("height_cm", "Height", "cm")}
          {field("weight_kg", "Weight", "kg")}
          {field("systolic_bp", "Blood pressure, upper number", "mmHg")}
          {field("diastolic_bp", "Blood pressure, lower number", "mmHg")}
          <div className="field field-wide">
            <span className="field-label">Cholesterol</span>
            <Segmented name="Cholesterol" value={cholesterol} onChange={setCholesterol} options={levels} />
          </div>
          <div className="field field-wide">
            <span className="field-label">Blood sugar</span>
            <Segmented name="Blood sugar" value={glucose} onChange={setGlucose} options={levels} />
          </div>
          <div className="field field-wide checks">
            <label><input type="checkbox" checked={smoker} onChange={(e) => setSmoker(e.target.checked)} /> I smoke</label>
            <label><input type="checkbox" checked={alcohol} onChange={(e) => setAlcohol(e.target.checked)} /> I drink alcohol regularly</label>
            <label><input type="checkbox" checked={active} onChange={(e) => setActive(e.target.checked)} /> I am physically active</label>
          </div>
        </div>

        <div className="vitals-actions">
          <button type="button" className="btn btn-quiet" onClick={onClose}>Cancel</button>
          <button type="submit" className="btn btn-primary">Attach vitals</button>
        </div>
      </form>
    </dialog>
  );
}
