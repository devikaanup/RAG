import { useEffect, useState } from "react";

export interface TextTypeProps {
  text: string[];
  typingSpeed?: number;
  pauseDuration?: number;
  deletingSpeed?: number;
  deleteMode?: "backspace" | "clear";
  typeEffect?: "none" | "fade";
  mistakes?: number;
  cursorStyle?: "underscore" | "bar" | "block";
  cursorGlide?: boolean;
  showCursor?: boolean;
  cursorColor?: string;
  prefixColor?: string;
  cursorBlinkDuration?: number;
  cursorCharacter?: string;
  prefix?: string;
  className?: string;
  loop?: boolean;
}

export default function TextType({
  text,
  typingSpeed = 75,
  pauseDuration = 1500,
  deletingSpeed = 50,
  deleteMode = "backspace",
  cursorStyle = "underscore",
  cursorGlide = true,
  showCursor = true,
  cursorColor = "currentColor",
  prefixColor = "currentColor",
  cursorBlinkDuration = 0.5,
  cursorCharacter = "_",
  prefix = "",
  className = "",
  loop = true,
}: TextTypeProps) {
  const [phraseIdx, setPhraseIdx] = useState(0);
  const [charIdx, setCharIdx] = useState(0);
  const [isDeleting, setIsDeleting] = useState(false);
  const [reducedMotion, setReducedMotion] = useState(false);

  useEffect(() => {
    const mq = window.matchMedia?.("(prefers-reduced-motion: reduce)");
    if (!mq) return;
    const sync = () => setReducedMotion(mq.matches);
    sync();
    mq.addEventListener("change", sync);
    return () => mq.removeEventListener("change", sync);
  }, []);

  useEffect(() => {
    if (reducedMotion || text.length === 0) return;

    const current = text[phraseIdx % text.length];
    let delay = typingSpeed;
    let timer: number;

    if (!isDeleting && charIdx < current.length) {
      delay = typingSpeed;
      timer = window.setTimeout(() => setCharIdx((c) => c + 1), delay);
    } else if (!isDeleting && charIdx >= current.length) {
      if (!loop && phraseIdx >= text.length - 1) return;
      timer = window.setTimeout(() => {
        if (deleteMode === "clear") {
          setCharIdx(0);
          setPhraseIdx((i) => (i + 1) % text.length);
        } else {
          setIsDeleting(true);
        }
      }, pauseDuration);
    } else if (isDeleting && charIdx > 0) {
      delay = deletingSpeed;
      timer = window.setTimeout(() => setCharIdx((c) => c - 1), delay);
    } else {
      setIsDeleting(false);
      setPhraseIdx((i) => (i + 1) % text.length);
      return;
    }

    return () => window.clearTimeout(timer);
  }, [charIdx, isDeleting, phraseIdx, text, typingSpeed, pauseDuration, deletingSpeed, deleteMode, loop, reducedMotion]);

  if (text.length === 0) return null;

  const fallbackText = text[text.length - 1];
  const current = text[phraseIdx % text.length];
  const displayed = reducedMotion ? fallbackText : current.slice(0, charIdx);

  const cursorGlyph =
    cursorStyle === "bar" ? "|" : cursorStyle === "block" ? "█" : cursorCharacter;

  return (
    <span className={`inline-flex items-baseline whitespace-pre ${className}`}>
      {prefix && (
        <span className="mr-1 font-mono" style={{ color: prefixColor }}>
          {prefix}
        </span>
      )}
      <span>{displayed}</span>
      {showCursor && !reducedMotion && (
        <span
          aria-hidden="true"
          className={`texttype-cursor inline-block font-mono leading-none ${
            cursorGlide ? "transition-transform duration-75 ease-out" : ""
          }`}
          style={{
            color: cursorColor,
            animationDuration: `${cursorBlinkDuration * 2}s`,
          }}
        >
          {cursorGlyph}
        </span>
      )}
    </span>
  );
}
