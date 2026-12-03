"use client";

import { useRef } from "react";

/**
 * Drag handle on the inner edge of a side panel. Drag with the mouse or touch, or focus it and use
 * the arrow keys; double click puts the default width back.
 * side="left": handle on the right edge of a left panel (dragging right makes it wider).
 * side="right": handle on the left edge of a right panel (dragging left makes it wider).
 */
export default function Resizer({
  side,
  width,
  min,
  max,
  defaultWidth,
  label,
  onChange,
}: {
  side: "left" | "right";
  width: number;
  min: number;
  max: number;
  defaultWidth: number;
  label: string;
  onChange: (w: number) => void;
}) {
  const start = useRef<{ x: number; w: number } | null>(null);
  const clamp = (w: number) => Math.round(Math.min(max, Math.max(min, w)));

  return (
    <div
      role="separator"
      aria-orientation="vertical"
      aria-label={label}
      aria-valuemin={min}
      aria-valuemax={max}
      aria-valuenow={width}
      tabIndex={0}
      className={`resizer resizer-${side}`}
      onPointerDown={(e) => {
        e.preventDefault();
        e.currentTarget.setPointerCapture(e.pointerId);
        start.current = { x: e.clientX, w: width };
        document.body.classList.add("is-resizing");
      }}
      onPointerMove={(e) => {
        if (!start.current) return;
        const dx = e.clientX - start.current.x;
        onChange(clamp(start.current.w + (side === "left" ? dx : -dx)));
      }}
      onPointerUp={(e) => {
        start.current = null;
        e.currentTarget.releasePointerCapture(e.pointerId);
        document.body.classList.remove("is-resizing");
      }}
      onDoubleClick={() => onChange(defaultWidth)}
      onKeyDown={(e) => {
        const step = e.shiftKey ? 48 : 16;
        const grow = side === "left" ? "ArrowRight" : "ArrowLeft";
        const shrink = side === "left" ? "ArrowLeft" : "ArrowRight";
        if (e.key === grow) onChange(clamp(width + step));
        else if (e.key === shrink) onChange(clamp(width - step));
        else if (e.key === "Home") onChange(defaultWidth);
        else return;
        e.preventDefault();
      }}
    />
  );
}
