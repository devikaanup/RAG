import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type ReactNode,
} from "react";

export interface RubberSegmentItem {
  value: string;
  label: string;
  icon?: ReactNode;
}

export type RubberSegmentOption = string | RubberSegmentItem;

export interface RubberSegmentProps {
  items: ReadonlyArray<RubberSegmentOption>;
  value?: string;
  defaultValue?: string;
  onChange?: (value: string, index: number) => void;
  trackColor?: string;
  thumbColor?: string;
  textColor?: string;
  activeTextColor?: string;
  size?: "sm" | "md" | "lg";
  radius?: number;
  inset?: number;
  equalSlots?: boolean;
  stretch?: number;
  squash?: number;
  speed?: number;
  glide?: number;
  draggable?: boolean;
  preset?: string;
  disabled?: boolean;
  ariaLabel?: string;
  className?: string;
}

interface SlotRect {
  left: number;
  right: number;
  width: number;
}

function normalizeItems(items: ReadonlyArray<RubberSegmentOption>): RubberSegmentItem[] {
  return items.map((item) =>
    typeof item === "string" ? { value: item, label: item } : item
  );
}

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

function prefersReducedMotion(): boolean {
  if (typeof window === "undefined" || !window.matchMedia) return false;
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

export default function RubberSegment({
  items,
  value,
  defaultValue,
  onChange,
  trackColor = "var(--surface-muted)",
  thumbColor = "var(--surface)",
  textColor = "var(--ink-muted)",
  activeTextColor = "var(--ink)",
  size = "md",
  radius = 13,
  inset = 4,
  equalSlots = true,
  stretch = 100,
  squash = 3,
  speed = 1,
  glide = 75,
  draggable = true,
  disabled = false,
  ariaLabel = "Segmented control",
  className = "",
}: RubberSegmentProps) {
  const normalized = normalizeItems(items);
  const isControlled = value !== undefined;
  const [internalValue, setInternalValue] = useState<string>(
    defaultValue ?? normalized[0]?.value ?? ""
  );
  const selectedValue = isControlled ? value : internalValue;
  const selectedIndex = Math.max(
    0,
    normalized.findIndex((it) => it.value === selectedValue)
  );

  const trackRef = useRef<HTMLDivElement>(null);
  const buttonRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const slotRectsRef = useRef<SlotRect[]>([]);
  const rafRef = useRef<number | null>(null);
  const lastTsRef = useRef<number | null>(null);
  const initializedRef = useRef(false);

  // Leading/trailing edge spring state for authentic rubber stretch.
  const physRef = useRef({
    left: 0,
    right: 0,
    vLeft: 0,
    vRight: 0,
    targetLeft: 0,
    targetRight: 0,
    baseWidth: 1,
    dragging: false,
    dragPointerId: -1,
    dragStartX: 0,
    dragStartLeft: 0,
    dragWidth: 0,
    moved: false,
    downIndex: 0,
  });

  const [thumbStyle, setThumbStyle] = useState<{
    left: number;
    width: number;
    scaleY: number;
    visible: boolean;
  }>({ left: 0, width: 0, scaleY: 1, visible: false });

  const [dragHoverIndex, setDragHoverIndex] = useState<number | null>(null);

  const measureSlots = useCallback((): SlotRect[] => {
    const track = trackRef.current;
    if (!track) return [];
    const trackRect = track.getBoundingClientRect();
    if (trackRect.width === 0) return [];
    const rects: SlotRect[] = [];
    for (let i = 0; i < normalized.length; i++) {
      const btn = buttonRefs.current[i];
      if (!btn) continue;
      const r = btn.getBoundingClientRect();
      rects.push({
        left: r.left - trackRect.left,
        right: r.right - trackRect.left,
        width: r.width,
      });
    }
    slotRectsRef.current = rects;
    return rects;
  }, [normalized.length]);

  const applyVisual = useCallback(
    (left: number, right: number, baseWidth: number) => {
      const width = Math.max(8, right - left);
      const extra = Math.max(0, width - baseWidth);
      const ratio = baseWidth > 0 ? extra / baseWidth : 0;
      const squashFactor = clamp(squash, 0, 10) * 0.035;
      const scaleY = 1 - Math.min(0.2, ratio * squashFactor);
      setThumbStyle({ left, width, scaleY, visible: true });
    },
    [squash]
  );

  const stopAnim = useCallback(() => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    lastTsRef.current = null;
  }, []);

  const stepSpring = useCallback(
    (ts: number) => {
      const p = physRef.current;
      if (p.dragging) {
        rafRef.current = null;
        lastTsRef.current = null;
        return;
      }

      const prevTs = lastTsRef.current ?? ts;
      lastTsRef.current = ts;
      const dtRaw = Math.min(0.05, Math.max(0.001, (ts - prevTs) / 1000));
      const dt = dtRaw * clamp(speed, 0.25, 3);

      // Glide maps 0..100 -> crisp..silky damping.
      const g = clamp(glide, 0, 100) / 100;
      // Stretch maps 0..100+ -> how far ahead the leading edge pulls.
      const s = clamp(stretch, 0, 160) / 100;

      const movingRight = p.targetLeft >= p.left;
      const leadK = 360 - g * 120;
      const trailK = leadK / (1 + s * 1.15);
      const leadD = 26 - g * 4;
      const trailD = 24 - g * 3;

      const kLeft = movingRight ? trailK : leadK;
      const dLeft = movingRight ? trailD : leadD;
      const kRight = movingRight ? leadK : trailK;
      const dRight = movingRight ? leadD : trailD;

      const aLeft = (p.targetLeft - p.left) * kLeft - p.vLeft * dLeft;
      const aRight = (p.targetRight - p.right) * kRight - p.vRight * dRight;

      p.vLeft += aLeft * dt;
      p.vRight += aRight * dt;
      p.left += p.vLeft * dt;
      p.right += p.vRight * dt;

      const done =
        Math.abs(p.targetLeft - p.left) < 0.25 &&
        Math.abs(p.targetRight - p.right) < 0.25 &&
        Math.abs(p.vLeft) < 0.5 &&
        Math.abs(p.vRight) < 0.5;

      if (done) {
        p.left = p.targetLeft;
        p.right = p.targetRight;
        p.vLeft = 0;
        p.vRight = 0;
        applyVisual(p.left, p.right, p.targetRight - p.targetLeft);
        rafRef.current = null;
        lastTsRef.current = null;
        return;
      }

      applyVisual(p.left, p.right, p.baseWidth);
      rafRef.current = requestAnimationFrame(stepSpring);
    },
    [applyVisual, glide, speed, stretch]
  );

  const animateToIndex = useCallback(
    (idx: number, immediate = false) => {
      const rects = slotRectsRef.current.length ? slotRectsRef.current : measureSlots();
      const target = rects[idx];
      if (!target) return;

      const p = physRef.current;
      p.targetLeft = target.left;
      p.targetRight = target.right;
      p.baseWidth = target.width;

      if (immediate || prefersReducedMotion() || !initializedRef.current) {
        stopAnim();
        p.left = target.left;
        p.right = target.right;
        p.vLeft = 0;
        p.vRight = 0;
        initializedRef.current = true;
        applyVisual(target.left, target.right, target.width);
        return;
      }

      if (rafRef.current === null) {
        lastTsRef.current = null;
        rafRef.current = requestAnimationFrame(stepSpring);
      }
    },
    [applyVisual, measureSlots, stepSpring, stopAnim]
  );

  useLayoutEffect(() => {
    const rects = measureSlots();
    if (!rects.length) return;
    animateToIndex(selectedIndex, !initializedRef.current);
  }, [selectedIndex, normalized.length, equalSlots, size, inset, measureSlots, animateToIndex]);

  useEffect(() => {
    const track = trackRef.current;
    if (!track || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => {
      const rects = measureSlots();
      if (!rects.length) return;
      animateToIndex(selectedIndex, true);
    });
    ro.observe(track);
    return () => ro.disconnect();
  }, [measureSlots, animateToIndex, selectedIndex]);

  useEffect(() => stopAnim, [stopAnim]);

  const commitIndex = (idx: number) => {
    const item = normalized[idx];
    if (!item || disabled) return;
    if (!isControlled) setInternalValue(item.value);
    if (idx !== selectedIndex) {
      onChange?.(item.value, idx);
    }
    animateToIndex(idx, false);
  };

  const findNearestIndex = (centerX: number): number => {
    const rects = slotRectsRef.current;
    if (!rects.length) return selectedIndex;
    let best = 0;
    let bestDist = Infinity;
    for (let i = 0; i < rects.length; i++) {
      const c = (rects[i].left + rects[i].right) / 2;
      const d = Math.abs(centerX - c);
      if (d < bestDist) {
        bestDist = d;
        best = i;
      }
    }
    return best;
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (disabled || !draggable || e.button !== 0) return;
    const track = trackRef.current;
    if (!track) return;
    const rects = measureSlots();
    if (!rects.length) return;

    const trackRect = track.getBoundingClientRect();
    const x = e.clientX - trackRect.left;
    const btnEl = (e.target as HTMLElement | null)?.closest('button[role="tab"]');
    const btnIdx = btnEl ? buttonRefs.current.findIndex((el) => el === btnEl) : -1;
    const clickedIdx = btnIdx >= 0 ? btnIdx : findNearestIndex(x);
    const p = physRef.current;

    stopAnim();
    p.dragging = true;
    p.dragPointerId = e.pointerId;
    p.dragStartX = e.clientX;
    p.dragStartLeft = p.left;
    p.dragWidth = p.right - p.left;
    p.moved = false;
    p.downIndex = clickedIdx;

    e.currentTarget.setPointerCapture(e.pointerId);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const p = physRef.current;
    if (!p.dragging || e.pointerId !== p.dragPointerId) return;
    const rects = slotRectsRef.current;
    if (!rects.length) return;

    const dx = e.clientX - p.dragStartX;
    if (Math.abs(dx) > 4) p.moved = true;
    if (!p.moved) return;

    const minLeft = rects[0].left;
    const maxRight = rects[rects.length - 1].right;
    const width = p.dragWidth;
    let nextLeft = p.dragStartLeft + dx;
    let nextRight = nextLeft + width;

    // Soft elastic resistance past either end.
    if (nextLeft < minLeft) {
      const over = minLeft - nextLeft;
      nextLeft = minLeft - over * 0.18;
      nextRight = nextLeft + width - over * 0.08;
    } else if (nextRight > maxRight) {
      const over = nextRight - maxRight;
      nextRight = maxRight + over * 0.18;
      nextLeft = nextRight - width + over * 0.08;
    }

    p.left = nextLeft;
    p.right = nextRight;
    p.vLeft = 0;
    p.vRight = 0;
    const center = (nextLeft + nextRight) / 2;
    const nearest = findNearestIndex(center);
    setDragHoverIndex(nearest);
    applyVisual(nextLeft, nextRight, width);
  };

  const finishDrag = (e: React.PointerEvent<HTMLDivElement>, cancelled = false) => {
    const p = physRef.current;
    if (!p.dragging || e.pointerId !== p.dragPointerId) return;

    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }

    const wasMoved = p.moved;
    const downIdx = p.downIndex;
    p.dragging = false;
    p.dragPointerId = -1;
    p.moved = false;
    setDragHoverIndex(null);

    if (cancelled) {
      animateToIndex(selectedIndex, false);
      return;
    }

    const targetIdx = wasMoved
      ? findNearestIndex((p.left + p.right) / 2)
      : downIdx;
    commitIndex(targetIdx);
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (disabled || !normalized.length) return;
    let next = selectedIndex;
    if (e.key === "ArrowRight") next = (selectedIndex + 1) % normalized.length;
    else if (e.key === "ArrowLeft")
      next = (selectedIndex - 1 + normalized.length) % normalized.length;
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = normalized.length - 1;
    else return;

    e.preventDefault();
    commitIndex(next);
    buttonRefs.current[next]?.focus();
  };

  const padClass =
    size === "lg"
      ? "px-4 py-2 text-sm"
      : size === "sm"
        ? "px-2.5 py-1 text-[0.6875rem]"
        : "px-3 py-1.5 text-xs";

  const visualActiveIndex = dragHoverIndex ?? selectedIndex;
  const thumbRadius = Math.max(4, radius - inset);

  return (
    <div
      ref={trackRef}
      role="tablist"
      aria-label={ariaLabel}
      onKeyDown={handleKeyDown}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={(e) => finishDrag(e, false)}
      onPointerCancel={(e) => finishDrag(e, true)}
      style={{
        backgroundColor: trackColor,
        borderRadius: `${radius}px`,
        padding: `${inset}px`,
        touchAction: draggable ? "pan-y" : undefined,
      }}
      className={`relative inline-grid select-none items-center ${
        equalSlots ? "auto-cols-fr grid-flow-col" : "grid-flow-col auto-cols-auto"
      } ${disabled ? "cursor-not-allowed opacity-55" : draggable ? "cursor-grab active:cursor-grabbing" : ""} ${className}`}
    >
      {/* Elastic rubber thumb */}
      <div
        aria-hidden="true"
        style={{
          backgroundColor: thumbColor,
          borderRadius: `${thumbRadius}px`,
          top: `${inset}px`,
          bottom: `${inset}px`,
          left: 0,
          width: `${thumbStyle.width}px`,
          transform: `translate3d(${thumbStyle.left}px, 0, 0) scaleY(${thumbStyle.scaleY})`,
          opacity: thumbStyle.visible ? 1 : 0,
          boxShadow: "0 1px 2px rgba(0, 0, 0, 0.08), 0 1px 1px rgba(0, 0, 0, 0.04)",
          willChange: "transform, width",
        }}
        className="pointer-events-none absolute z-0"
      />

      {normalized.map((item, idx) => {
        const isActive = idx === visualActiveIndex;
        return (
          <button
            key={item.value}
            ref={(el) => {
              buttonRefs.current[idx] = el;
            }}
            type="button"
            role="tab"
            disabled={disabled}
            aria-selected={idx === selectedIndex}
            tabIndex={idx === selectedIndex ? 0 : -1}
            onClick={(e) => {
              // When draggable is enabled, pointerUp already commits cleanly;
              // still handle keyboard-triggered clicks (detail === 0).
              if (!draggable || e.detail === 0) {
                commitIndex(idx);
              }
            }}
            style={{
              color: isActive ? activeTextColor : textColor,
              borderRadius: `${thumbRadius}px`,
            }}
            className={`relative z-10 inline-flex items-center justify-center gap-1.5 whitespace-nowrap font-medium transition-colors duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]/40 ${padClass}`}
          >
            {item.icon}
            <span>{item.label}</span>
          </button>
        );
      })}
    </div>
  );
}
