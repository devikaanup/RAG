import { useEffect, useState } from "react";
import { BarChart3, FileText, Moon, Search, Sun } from "lucide-react";
import { IS_DEMO_MODE } from "./api";
import AskView from "./components/AskView";
import DocumentsView from "./components/DocumentsView";
import EvalView from "./components/EvalView";

type Tab = "ask" | "docs" | "eval";
type Theme = "light" | "dark";

function getInitialTheme(): Theme {
  try {
    const saved = window.localStorage.getItem("rag-theme");
    if (saved === "light" || saved === "dark") return saved;
  } catch {
    // ignore storage errors
  }
  return "dark";
}

export default function App() {
  const [tab, setTab] = useState<Tab>("ask");
  const [theme, setTheme] = useState<Theme>(getInitialTheme);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    try {
      window.localStorage.setItem("rag-theme", theme);
    } catch {
      // ignore storage errors
    }
  }, [theme]);

  return (
    <div className="flex min-h-screen flex-col">
      {/* Top header */}
      <header className="border-b border-[var(--border)] bg-[var(--surface)]">
        <div className="mx-auto flex max-w-[1360px] flex-wrap items-center justify-between gap-4 px-5 py-3.5">
          <div className="flex items-center gap-2.5">
            <h1 className="text-base font-semibold tracking-tight text-[var(--ink)]">
              Azure Functions Hybrid-Search RAG
            </h1>
            {IS_DEMO_MODE && (
              <a
                href="https://github.com/devikaanup/RAG"
                target="_blank"
                rel="noreferrer"
                title="Browser sandbox using captured RAG snapshots and local BM25"
                className="inline-flex items-center rounded-full border border-[var(--border)] bg-[var(--surface-subtle)] px-2.5 py-0.5 font-mono text-[0.6875rem] font-medium text-[var(--ink-muted)] transition hover:border-[var(--accent)] hover:text-[var(--ink)]"
              >
                Sandbox
              </a>
            )}
          </div>

          <button
            type="button"
            onClick={() => setTheme((t) => (t === "light" ? "dark" : "light"))}
            aria-label={`Switch to ${theme === "light" ? "dark" : "light"} theme`}
            title={`Switch to ${theme === "light" ? "dark" : "light"} theme`}
            className="inline-flex items-center gap-1.5 rounded border border-[var(--border)] bg-[var(--surface-subtle)] px-2.5 py-1 text-xs font-medium text-[var(--ink-body)] transition hover:border-[var(--accent)] hover:text-[var(--accent)]"
          >
            {theme === "light" ? (
              <>
                <Moon className="h-3.5 w-3.5" />
                Dark
              </>
            ) : (
              <>
                <Sun className="h-3.5 w-3.5" />
                Light
              </>
            )}
          </button>
        </div>

        {/* Navigation tabs */}
        <nav className="mx-auto flex max-w-[1360px] gap-1 px-5">
          {(
            [
              { id: "ask", label: "Ask", icon: Search },
              { id: "docs", label: "Documents", icon: FileText },
              { id: "eval", label: "Eval", icon: BarChart3 },
            ] as const
          ).map(({ id, label, icon: Icon }) => {
            const active = tab === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => setTab(id)}
                className={`inline-flex items-center gap-1.5 border-b-2 px-3 py-2.5 text-xs font-medium transition ${
                  active
                    ? "border-[var(--accent)] text-[var(--accent)]"
                    : "border-transparent text-[var(--ink-muted)] hover:text-[var(--ink)]"
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                {label}
              </button>
            );
          })}
        </nav>
      </header>

      {/* Main content — keep all tabs mounted so state is preserved across switches */}
      <main className="mx-auto w-full max-w-[1360px] flex-1 px-5 py-6">
        <div className={tab === "ask" ? "" : "hidden"}>
          <AskView />
        </div>
        <div className={tab === "docs" ? "" : "hidden"}>
          <DocumentsView />
        </div>
        <div className={tab === "eval" ? "" : "hidden"}>
          <EvalView />
        </div>
      </main>
    </div>
  );
}
