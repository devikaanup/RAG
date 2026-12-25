import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { Check, ChevronDown } from "lucide-react";

export interface GlideSelectOption<T extends string = string> {
  value: T;
  label: string;
  tag?: string;
}

export interface GlideSelectProps<T extends string = string> {
  options: GlideSelectOption<T>[];
  value?: T;
  defaultValue?: T;
  onChange?: (value: T, option: GlideSelectOption<T>) => void;
  ariaLabel?: string;
  showTags?: boolean;
  accentColor?: string;
  surfaceColor?: string;
  highlightColor?: string;
  textColor?: string;
  size?: "sm" | "md" | "lg";
  radius?: number;
  menuWidth?: number;
  placement?: "bottom" | "top";
  align?: "left" | "right";
  popDuration?: number;
  glideDuration?: number;
  rememberPosition?: boolean;
  disabled?: boolean;
}

export default function GlideSelect<T extends string = string>({
  options,
  value,
  defaultValue,
  onChange,
  ariaLabel = "Select option",
  showTags = false,
  accentColor = "var(--accent)",
  surfaceColor = "var(--surface)",
  highlightColor = "var(--surface-muted)",
  textColor = "var(--ink)",
  size = "sm",
  radius = 12,
  menuWidth = 220,
  placement = "bottom",
  align = "right",
  popDuration = 180,
  glideDuration = 220,
  rememberPosition = true,
  disabled = false,
}: GlideSelectProps<T>) {
  const isControlled = value !== undefined;
  const [internalValue, setInternalValue] = useState<T | undefined>(
    defaultValue ?? options[0]?.value
  );
  const selectedValue = isControlled ? value : internalValue;
  const selectedIndex = Math.max(
    0,
    options.findIndex((o) => o.value === selectedValue)
  );
  const selectedOption = options[selectedIndex];

  const [open, setOpen] = useState(false);
  const [activeIdx, setActiveIdx] = useState(selectedIndex);
  const [highlightStyle, setHighlightStyle] = useState<{
    y: number;
    h: number;
    visible: boolean;
  }>({ y: 0, h: 0, visible: false });

  const containerRef = useRef<HTMLDivElement>(null);
  const optionRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const lastHoveredIdx = useRef<number>(selectedIndex);

  useEffect(() => {
    if (open) {
      setActiveIdx(rememberPosition ? lastHoveredIdx.current : selectedIndex);
    }
  }, [open, rememberPosition, selectedIndex]);

  useLayoutEffect(() => {
    if (!open) {
      setHighlightStyle((prev) => ({ ...prev, visible: false }));
      return;
    }
    const target = optionRefs.current[activeIdx];
    if (target) {
      setHighlightStyle({
        y: target.offsetTop,
        h: target.offsetHeight,
        visible: true,
      });
    }
  }, [open, activeIdx, options.length]);

  useEffect(() => {
    if (!open) return;
    const onOutside = (e: MouseEvent) => {
      if (containerRef.current && !containerRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setOpen(false);
      } else if (e.key === "ArrowDown") {
        e.preventDefault();
        setActiveIdx((i) => {
          const next = (i + 1) % options.length;
          lastHoveredIdx.current = next;
          return next;
        });
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        setActiveIdx((i) => {
          const next = (i - 1 + options.length) % options.length;
          lastHoveredIdx.current = next;
          return next;
        });
      } else if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        const opt = options[activeIdx];
        if (opt) {
          if (!isControlled) setInternalValue(opt.value);
          lastHoveredIdx.current = activeIdx;
          onChange?.(opt.value, opt);
          setOpen(false);
        }
      }
    };
    document.addEventListener("mousedown", onOutside);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onOutside);
      document.removeEventListener("keydown", onKey);
    };
  }, [open, activeIdx, options, isControlled, onChange]);

  const selectOption = (opt: GlideSelectOption<T>, idx: number) => {
    if (!isControlled) setInternalValue(opt.value);
    lastHoveredIdx.current = idx;
    onChange?.(opt.value, opt);
    setOpen(false);
  };

  const padClass =
    size === "lg" ? "px-4 py-2.5 text-sm" : size === "md" ? "px-3 py-1.5 text-xs" : "px-2.5 py-1 text-xs";

  const posClass = `${placement === "top" ? "bottom-full mb-1.5" : "top-full mt-1.5"} ${align === "right" ? "right-0" : "left-0"
    }`;
  const origin = `${placement === "top" ? "bottom" : "top"} ${align === "right" ? "right" : "left"}`;

  return (
    <div ref={containerRef} className="relative inline-block">
      <button
        type="button"
        disabled={disabled}
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-label={ariaLabel}
        onClick={() => !disabled && setOpen((o) => !o)}
        style={{
          backgroundColor: surfaceColor,
          color: textColor,
          borderRadius: `${Math.min(radius, 8)}px`,
        }}
        className={`inline-flex items-center justify-between gap-2 border border-[var(--input-border)] font-medium transition hover:border-[var(--accent)] disabled:cursor-not-allowed disabled:opacity-50 ${padClass}`}
      >
        <span>{selectedOption?.label ?? "Select"}</span>
        <ChevronDown
          className="h-3.5 w-3.5 text-[var(--ink-muted)] transition-transform"
          style={{
            transform: open ? "rotate(180deg)" : "rotate(0deg)",
            transitionDuration: `${popDuration}ms`,
          }}
        />
      </button>

      <div
        role="listbox"
        aria-label={ariaLabel}
        aria-hidden={!open}
        style={{
          width: `${menuWidth}px`,
          backgroundColor: surfaceColor,
          color: textColor,
          borderRadius: `${radius}px`,
          transformOrigin: origin,
          transitionDuration: `${popDuration}ms`,
          transitionTimingFunction: "cubic-bezier(0.22, 1, 0.36, 1)",
          opacity: open ? 1 : 0,
          transform: open
            ? "scale(1) translateY(0)"
            : `scale(0.95) translateY(${placement === "top" ? "4px" : "-4px"})`,
          pointerEvents: open ? "auto" : "none",
        }}
        className={`absolute z-40 border border-[var(--border)] p-1.5 shadow-lg transition-[opacity,transform] ${posClass}`}
      >
        <div className="relative">
          {/* Gliding shared highlight pill */}
          <div
            aria-hidden="true"
            style={{
              backgroundColor: highlightColor,
              borderRadius: `${Math.max(6, radius - 4)}px`,
              height: `${highlightStyle.h}px`,
              transform: `translateY(${highlightStyle.y}px)`,
              opacity: highlightStyle.visible ? 1 : 0,
              transitionProperty: "transform, height, opacity",
              transitionDuration: `${glideDuration}ms`,
              transitionTimingFunction: "cubic-bezier(0.22, 1, 0.36, 1)",
            }}
            className="pointer-events-none absolute inset-x-0 top-0"
          />

          {options.map((opt, idx) => {
            const isSelected = opt.value === selectedValue;
            return (
              <button
                key={opt.value}
                ref={(el) => {
                  optionRefs.current[idx] = el;
                }}
                type="button"
                role="option"
                aria-selected={isSelected}
                onMouseEnter={() => {
                  setActiveIdx(idx);
                  lastHoveredIdx.current = idx;
                }}
                onClick={() => selectOption(opt, idx)}
                className="relative z-10 flex w-full items-center justify-between gap-2 rounded-md px-2.5 py-2 text-left text-xs transition-colors"
              >
                <span className="flex items-center gap-1.5">
                  <Check
                    className="h-3.5 w-3.5 shrink-0 transition-opacity"
                    style={{
                      color: accentColor,
                      opacity: isSelected ? 1 : 0,
                    }}
                  />
                  <span className={isSelected ? "font-semibold" : "font-medium"}>
                    {opt.label}
                  </span>
                </span>
                {showTags && opt.tag && (
                  <span className="font-mono text-[0.625rem] text-[var(--ink-muted)]">
                    {opt.tag}
                  </span>
                )}
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
}
