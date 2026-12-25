import { useEffect, useRef } from "react";

export interface TextSwapProps {
  phrases: string[];
  intervalMs?: number;
  swapDurationMs?: number;
  className?: string;
}

/**
 * Three-phase text state swap driven by CSS transitions:
 * 1. Add `.is-exit` -> old text slides up + blurs + fades.
 * 2. After `--text-swap-dur`: update textContent, add `.is-enter-start`.
 * 3. Force reflow, remove `.is-enter-start` -> new text animates into place.
 */
export default function TextSwap({
  phrases,
  intervalMs = 3000,
  swapDurationMs = 150,
  className = "",
}: TextSwapProps) {
  const spanRef = useRef<HTMLSpanElement>(null);
  const idxRef = useRef(0);

  useEffect(() => {
    const el = spanRef.current;
    if (!el || phrases.length === 0) return;
    idxRef.current = 0;
    el.textContent = phrases[0];

    const reduced = window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches ?? false;
    if (reduced || phrases.length < 2) return;

    let swapTimer: number | undefined;
    const interval = window.setInterval(() => {
      const node = spanRef.current;
      if (!node) return;
      node.classList.add("is-exit");
      swapTimer = window.setTimeout(() => {
        const current = spanRef.current;
        if (!current) return;
        idxRef.current = (idxRef.current + 1) % phrases.length;
        current.textContent = phrases[idxRef.current];
        current.classList.remove("is-exit");
        current.classList.add("is-enter-start");
        // Force synchronous reflow before removing `.is-enter-start`
        void current.offsetWidth;
        current.classList.remove("is-enter-start");
      }, swapDurationMs);
    }, intervalMs);

    return () => {
      window.clearInterval(interval);
      if (swapTimer !== undefined) window.clearTimeout(swapTimer);
    };
  }, [phrases, intervalMs, swapDurationMs]);

  return (
    <span ref={spanRef} className={`t-text-swap ${className}`}>
      {phrases[0] ?? ""}
    </span>
  );
}
