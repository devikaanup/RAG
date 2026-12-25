import type { ReactNode } from "react";

interface MarkdownAnswerProps {
  text: string;
  renderCitation: (id: number, key: string) => ReactNode;
}

type Block =
  | { kind: "paragraph"; lines: string[] }
  | { kind: "list"; items: string[] };

const INLINE_TOKEN_SOURCE =
  "(`[^`]+`|\\*\\*[^*]+(?:\\*(?!\\*)[^*]*)*\\*\\*|\\*(?!\\s)[^*\\n]+(?<!\\s)\\*|\\[\\s*\\d+(?:\\s*[,;]\\s*\\d+)*\\s*\\])";

function parseBlocks(text: string): Block[] {
  const lines = text.replace(/\r\n/g, "\n").split("\n");
  const blocks: Block[] = [];
  let paraBuf: string[] = [];
  let listBuf: string[] = [];

  const flushPara = () => {
    if (paraBuf.length > 0) {
      blocks.push({ kind: "paragraph", lines: paraBuf });
      paraBuf = [];
    }
  };

  const flushList = () => {
    if (listBuf.length > 0) {
      blocks.push({ kind: "list", items: listBuf });
      listBuf = [];
    }
  };

  for (const rawLine of lines) {
    const trimmed = rawLine.trim();
    if (!trimmed) {
      flushPara();
      flushList();
      continue;
    }

    const bulletMatch = rawLine.match(/^\s*[-*]\s+(.*)$/);
    if (bulletMatch) {
      flushPara();
      listBuf.push(bulletMatch[1].trim());
      continue;
    }

    flushList();
    paraBuf.push(trimmed);
  }

  flushPara();
  flushList();
  return blocks;
}

function renderInline(
  text: string,
  renderCitation: (id: number, key: string) => ReactNode,
  keyPrefix: string
): ReactNode[] {
  const nodes: ReactNode[] = [];
  const re = new RegExp(INLINE_TOKEN_SOURCE, "g");
  let lastIndex = 0;
  let match: RegExpExecArray | null;

  let tokIdx = 0;
  while ((match = re.exec(text)) !== null) {
    if (match[0].length === 0) {
      re.lastIndex++;
      continue;
    }
    if (match.index > lastIndex) {
      nodes.push(text.slice(lastIndex, match.index));
    }

    const token = match[0];
    const tokenKey = `${keyPrefix}-${tokIdx++}`;

    if (token.startsWith("`") && token.endsWith("`") && token.length >= 2) {
      nodes.push(
        <code
          key={tokenKey}
          className="rounded border border-[var(--border)] bg-[var(--surface-subtle)] px-1 py-0.5 font-mono text-[0.8em] text-[var(--ink)]"
        >
          {token.slice(1, -1)}
        </code>
      );
    } else if (token.startsWith("**") && token.endsWith("**") && token.length >= 4) {
      nodes.push(
        <strong key={tokenKey} className="font-semibold text-[var(--ink)]">
          {renderInline(token.slice(2, -2), renderCitation, `${tokenKey}-b`)}
        </strong>
      );
    } else if (token.startsWith("*") && token.endsWith("*") && token.length >= 3) {
      nodes.push(
        <em key={tokenKey} className="italic">
          {renderInline(token.slice(1, -1), renderCitation, `${tokenKey}-em`)}
        </em>
      );
    } else {
      const citMatch = token.match(/^\[\s*(\d+(?:\s*[,;]\s*\d+)*)\s*\]$/);
      if (citMatch) {
        const ids = citMatch[1]
          .split(/[,;]/)
          .map((s) => Number(s.trim()))
          .filter((n) => !Number.isNaN(n));
        nodes.push(
          <span key={tokenKey} className="inline-flex items-center gap-0.5 align-baseline">
            {ids.map((id, i) => renderCitation(id, `${tokenKey}-c${i}-${id}`))}
          </span>
        );
      } else {
        nodes.push(token);
      }
    }

    lastIndex = match.index + token.length;
  }

  if (lastIndex < text.length) {
    nodes.push(text.slice(lastIndex));
  }

  return nodes;
}

export default function MarkdownAnswer({ text, renderCitation }: MarkdownAnswerProps) {
  const blocks = parseBlocks(text);

  return (
    <div className="space-y-2.5 text-[0.875rem] leading-6 text-[var(--ink)]">
      {blocks.map((block, bIdx) => {
        if (block.kind === "list") {
          return (
            <ul key={bIdx} className="list-disc space-y-1.5 pl-5">
              {block.items.map((item, iIdx) => (
                <li key={iIdx} className="pl-0.5">
                  {renderInline(item, renderCitation, `b${bIdx}-i${iIdx}`)}
                </li>
              ))}
            </ul>
          );
        }

        return (
          <p key={bIdx}>
            {block.lines.map((line, lIdx) => (
              <span key={lIdx}>
                {lIdx > 0 && <br />}
                {renderInline(line, renderCitation, `b${bIdx}-l${lIdx}`)}
              </span>
            ))}
          </p>
        );
      })}
    </div>
  );
}
