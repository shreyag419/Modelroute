import { createPortal } from "react-dom";
import { lazy, Suspense, useRef, useState, useEffect } from "react";
import { Sparkles, Copy, RotateCcw, Square } from "lucide-react";
import { api, deployment, request, type Decision } from "./api";
const Markdown = lazy(() => import("./Markdown"));

type Usage = { prompt_tokens?: number; completion_tokens?: number };
export type Quota = {
  visitor_remaining: number;
  global_remaining: number;
  reset_at: string;
};
export type Capability = { enabled: boolean; quota?: Quota };
type Chunk =
  | { type: "quota"; quota: Quota }
  | { type: "route"; decision: Decision }
  | { type: "delta"; text: string; model: string | null }
  | { type: "error"; message: string }
  | {
      type: "done";
      model: string | null;
      latency_ms: number;
      usage: Usage;
      truncated: boolean;
    };

export async function receive(res: Response, update: (item: Chunk) => void) {
  if (!res.ok)
    throw Error(
      (await res.json().catch(() => null))?.detail || "Generation unavailable.",
    );
  if (!res.body) throw Error("Empty stream.");
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done)
        throw Error("Connection interrupted. Answer may be incomplete.");
      buffer += value;
      const lines = buffer.split("\n");
      buffer = lines.pop()!;
      for (const line of lines) {
        const event: Chunk = JSON.parse(line);
        update(event);
        if (event.type === "done" || event.type === "error") return;
      }
    }
  } finally {
    await reader.cancel().catch(() => {});
  }
}

let privateCapability: Promise<Capability> | undefined;
export function Answer({
  capability,
  onQuota,
  refreshQuota,
  slot,
  payload,
  allowed,
  busy,
  setBusy,
  onRoute,
}: {
  capability?: Capability;
  onQuota: (q: Quota) => void;
  refreshQuota: () => void;
  slot: HTMLDivElement | null;
  payload: object;
  allowed: boolean;
  busy: boolean;
  setBusy: (v: boolean) => void;
  onRoute: (d?: Decision) => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [configured, enable] = useState<boolean>();
  const demo = deployment === "demo";
  const quota = capability?.quota;
  const enabled = demo
    ? !!(
        capability?.enabled &&
        quota &&
        quota.visitor_remaining &&
        quota.global_remaining
      )
    : configured;
  const [text, T] = useState(""),
    [error, E] = useState(""),
    [model, M] = useState<string | null>(null);
  const [stats, S] = useState<Extract<Chunk, { type: "done" }>>();
  const [running, R] = useState(false),
    [copy, C] = useState("Copy");
  const controller = useRef<AbortController | null>(null);
  useEffect(() => {
    if (!demo)
      (privateCapability ??= api<{ enabled: boolean }>("/api/generation"))
        .then((r) => enable(r.enabled))
        .catch(() => enable(false));
    return () => controller.current?.abort();
  }, []);
  async function start() {
    if (!enabled || busy || !allowed || controller.current) return;
    const ctrl = new AbortController();
    controller.current = ctrl;
    R(true);
    setBusy(true);
    T("");
    E("");
    M(null);
    S(undefined);
    C("Copy");
    onRoute();
    try {
      const res = await request(
        "/api/generate",
        { ...payload, consent: true },
        ctrl.signal,
      );
      await receive(res, (event) => {
        if (event.type === "quota") onQuota(event.quota);
        if (event.type === "route") onRoute(event.decision);
        if (event.type === "delta") {
          T((t) => t + event.text);
          M(event.model);
        }
        if (event.type === "error") E(event.message);
        if (event.type === "done") {
          S(event);
          M(event.model);
        }
      });
    } catch {
      E(
        ctrl.signal.aborted
          ? "Generation stopped."
          : "Generation unavailable or interrupted. Check the connection and free quota.",
      );
    } finally {
      controller.current = null;
      R(false);
      setBusy(false);
      if (demo) refreshQuota();
    }
  }
  if (!slot) return null;
  if (demo && !enabled && !running && !text && !error) return null;
  if (!demo && !enabled)
    return (
      <>
        {createPortal(
          <button
            className="primary"
            disabled={enabled === undefined}
            onClick={() => dialog.current?.showModal()}
          >
            <Sparkles />
            Set up AI answers
          </button>,
          slot,
        )}
        <dialog className="aiSetup" ref={dialog}>
          <h2>Enable free AI answers</h2>
          <p>Generation is off. Routing and previews still work.</p>
          {deployment === "local" ? (
            <>
              <p>
                Get a{" "}
                <a
                  href="https://openrouter.ai/keys"
                  target="_blank"
                  rel="noreferrer"
                >
                  private OpenRouter key
                </a>
                . In the ModelRoute folder run this command in a terminal.
              </p>
              <pre>python enable_answers.py</pre>
              <p>
                Enter the key at the hidden prompt, then reload this page once
                Docker is ready.
              </p>
            </>
          ) : (
            <p>
              Ask your operator to start the private stack with
              compose.generation.yaml and the OpenRouter secret.
            </p>
          )}
          <button onClick={() => dialog.current?.close()}>Close</button>
        </dialog>
      </>
    );
  return (
    <>
      {createPortal(
        <>
          {demo && !enabled && !running ? null : running ? (
            <button onClick={() => controller.current?.abort()}>
              <Square /> Stop
            </button>
          ) : (
            <button
              className="primary"
              disabled={!enabled || !allowed || busy}
              onClick={start}
            >
              {text ? (
                <>
                  <RotateCcw />
                  Regenerate
                </>
              ) : (
                <>
                  <Sparkles />
                  Route &amp; Generate
                </>
              )}
            </button>
          )}
        </>,
        slot,
      )}
      {(running || text || error) && (
        <section className="answer">
          <div className="between gap-3 flex-wrap">
            <h2>
              <Sparkles /> Free AI answer
            </h2>
            <div className="flex gap-2 flex-wrap">
              {text && (
                <button
                  onClick={async () => {
                    try {
                      await navigator.clipboard.writeText(text);
                      C("Copied");
                    } catch {
                      C("Copy manually");
                    }
                  }}
                >
                  <Copy />
                  {copy}
                </button>
              )}
            </div>
          </div>
          <p>
            A free provider answers independently of the historical
            recommendation. No session budget is spent.
          </p>
          {(running || text) && (
            <div className="answerMeta" role="status">
              Execution model ·{" "}
              {model || (running ? "Selecting a free model…" : "Unreported")}{" "}
              {running && " · Generating…"}
            </div>
          )}
          {text && (
            <div className="answerBody">
              {running ? (
                <div className="whitespace-pre-wrap">{text}</div>
              ) : (
                <Suspense fallback={text}>
                  <Markdown text={text} />
                </Suspense>
              )}
            </div>
          )}
          {stats && (
            <small>
              Generation · {(stats.latency_ms / 1000).toFixed(2)} s · Input
              tokens {stats.usage.prompt_tokens ?? "—"} · Output tokens{" "}
              {stats.usage.completion_tokens ?? "—"}
              {stats.truncated ? " · Output limit reached" : ""}
            </small>
          )}
          {error && <p role="alert">{error}</p>}
        </section>
      )}{" "}
    </>
  );
}
