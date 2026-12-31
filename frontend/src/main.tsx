import { Answer, type Capability } from "./Answer";
import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Moon,
  Sun,
  Code2,
  Sigma,
  PenLine,
  PanelLeft,
  ArrowUpRight,
  Eye,
  ShieldCheck,
  ArrowRight,
  BookOpen,
  Boxes,
  ChevronRight,
  FlaskConical,
  Workflow,
  History as HistoryIcon,
  LayoutDashboard,
  Menu,
  Settings2,
  SquareTerminal,
  Waypoints,
  X,
  RefreshCw,
  Cpu,
  Plus,
} from "lucide-react";
import {
  api,
  configure,
  deployment,
  Decision,
  Mode,
  Session,
  Stats,
  Model,
  Research,
  money,
} from "./api";
import {
  ModeSelect,
  Predictions,
  Recommendation,
  SessionEditor,
} from "./components";
import { Overview, Lab, Explorer, Settings, History } from "./pages";
import "@fontsource-variable/geist/index.css";
import "@fontsource-variable/geist-mono/index.css";
import "./style.css";

const nav = [
  [
    "Overview",
    LayoutDashboard,
    "Activity in this workspace, based on logged decisions.",
  ],
  [
    "Playground",
    SquareTerminal,
    "Compare quality and cost across 11 models before routing your prompt.",
  ],
  [
    "Model Explorer",
    Boxes,
    "Inspect historical candidates alongside the latest logged predictions.",
  ],
  [
    "Research Lab",
    FlaskConical,
    "Seven research phases · historical observations only.",
  ],
  [
    "Request History",
    HistoryIcon,
    "Search decisions or select a timestamp to inspect the full comparison.",
  ],
  [
    "Settings",
    Settings2,
    "Configure this browser, manage budgets and inspect inference versions.",
  ],
] as const;
const samples = [
  [
    "Code",
    "Write a Python function that merges overlapping intervals. Explain the time complexity and include two edge cases.",
  ],
  [
    "Math",
    "A train travels 180 miles in 3 hours. How far will it travel in 45 minutes at the same speed?",
  ],
  [
    "Writing",
    "Write a concise product update explaining why a scheduled release has been delayed by one week.",
  ],
];
let publicGeneration = false;
function Playground({
  demo,
  remember,
  sessions,
  sid,
  change,
  refresh,
}: {
  demo: boolean;
  remember: (d: Decision) => void;
  sessions: Session[];
  sid: string;
  change: (id: string) => void;
  refresh: () => void;
}) {
  const [prompt, P] = useState(samples[0][1]),
    [mode, M] = useState<Mode>((!demo && localStorage.mode) || "balanced"),
    [cap, C] = useState((!demo && localStorage.cap) || "1");
  const [d, D] = useState<Decision>(),
    [busy, B] = useState(false),
    [error, E] = useState(""),
    [editor, U] = useState(false);
  const session = sessions.find((x) => x.id === sid);
  const allowed =
    !!prompt.trim() &&
    (mode !== "balanced" || (!!cap && +cap >= 0 && +cap <= 100)) &&
    (mode !== "saver" || !!session);
  const [capability, setCapability] = useState<Capability>();
  const refreshQuota = () =>
    api<Capability>("/api/generation")
      .then(setCapability)
      .catch(() => setCapability({ enabled: false }));
  useEffect(() => {
    if (!demo || !publicGeneration) return;
    refreshQuota();
    const timer = window.setInterval(refreshQuota, 60000);
    window.addEventListener("focus", refreshQuota);
    return () => {
      window.clearInterval(timer);
      window.removeEventListener("focus", refreshQuota);
    };
  }, [demo]);
  const quota = capability?.quota;
  const available =
    !!quota && quota.visitor_remaining > 0 && quota.global_remaining > 0;
  const [actionSlot, setActionSlot] = useState<HTMLDivElement | null>(null);
  const [revision, resetAnswer] = useState(0);
  const payload = {
    prompt,
    policy: mode,
    cap: mode === "balanced" ? +cap : undefined,
    session_id: mode === "saver" ? sid : undefined,
  };
  async function submit(preview = demo) {
    if (busy) return;
    if (!allowed) return;
    E("");
    B(true);
    D(undefined);
    resetAnswer((v) => v + 1);
    try {
      const response = await api<Decision>(
        preview ? "/api/compare" : "/api/route",
        payload,
      );
      D(response);
      if (demo) remember(response);
      if (!preview) refresh();
    } catch (e) {
      E((e as Error).message);
    } finally {
      B(false);
    }
  }
  useEffect(() => {
    if (mode !== "saver") submit(true);
  }, []);
  return (
    <>
      <div className="two play">
        <section>
          <div className="between">
            <h2>
              <SquareTerminal /> Input prompt
            </h2>
            <div className="flex gap-2 items-center">
              {" "}
              {!demo && (
                <button
                  className="textbtn"
                  disabled={!allowed || busy}
                  onClick={() => submit(true)}
                >
                  <Eye /> Preview
                </button>
              )}
              <button
                className="textbtn"
                disabled={busy}
                onClick={() => {
                  P("");
                  D(undefined);
                  resetAnswer((v) => v + 1);
                }}
              >
                Clear
              </button>
            </div>
          </div>
          <div className="prompt">
            <textarea
              aria-label="Prompt"
              placeholder="Enter your prompt here…"
              maxLength={12000}
              disabled={busy}
              value={prompt}
              onChange={(e) => {
                P(e.target.value);
                D(undefined);
                resetAnswer((v) => v + 1);
              }}
            />
            <div className="between">
              <div className="samples">
                {samples.map(([k, v]) => (
                  <button
                    key={k}
                    aria-pressed={prompt === v}
                    disabled={busy}
                    onClick={() => {
                      P(v);
                      D(undefined);
                      resetAnswer((v) => v + 1);
                    }}
                  >
                    {k === "Code" ? (
                      <Code2 />
                    ) : k === "Math" ? (
                      <Sigma />
                    ) : (
                      <PenLine />
                    )}
                    {k}
                  </button>
                ))}
              </div>
              <small>{prompt.length} / 12,000</small>
            </div>
          </div>
          <fieldset disabled={busy}>
            <ModeSelect
              mode={mode}
              onChange={(v) => {
                M(v);
                D(undefined);
                resetAnswer((v) => v + 1);
              }}
            />
            {mode === "balanced" ? (
              <label>
                Cost cap · USD / 1K
                <input
                  aria-label="Cost cap"
                  type="number"
                  min="0"
                  max="100"
                  step="any"
                  value={cap}
                  onChange={(e) => {
                    C(e.target.value);
                    D(undefined);
                    resetAnswer((v) => v + 1);
                  }}
                />
              </label>
            ) : mode === "saver" ? (
              <label>
                Session
                <select
                  aria-label="Session"
                  value={sid}
                  onChange={(e) => {
                    change(e.target.value);
                    D(undefined);
                    resetAnswer((v) => v + 1);
                  }}
                >
                  <option value="">Choose session</option>
                  {sessions.map((s) => (
                    <option value={s.id} key={s.id}>
                      {s.id.slice(0, 8)} · {money(s.remaining, 6)}
                    </option>
                  ))}
                </select>
              </label>
            ) : (
              <p>No cap or session budget is applied.</p>
            )}
          </fieldset>
          {mode === "saver" && (
            <button
              className="textbtn"
              disabled={busy}
              onClick={() => U(!editor)}
            >
              <Plus /> {editor ? "Close session editor" : "New budget session"}
            </button>
          )}
          <div className="promptActions">
            <button
              className={demo && !available ? "primary grow" : "grow"}
              disabled={!allowed || busy}
              onClick={() => submit()}
            >
              {busy ? "Routing…" : demo ? "Compare models" : "Route prompt"}{" "}
              {demo && <ArrowRight />}
            </button>
            {(!demo || publicGeneration) && (
              <div ref={setActionSlot} className="actionSlot" />
            )}
          </div>
          {demo && quota && (
            <div className="quota" role="status">
              <strong>
                {available
                  ? "Free answers left today"
                  : "Daily limit reached � Comparisons still available"}
              </strong>
              <span>
                {quota.visitor_remaining} of 5 on this network �{" "}
                {quota.global_remaining} of 40 sitewide
              </span>
              <small>Resets at 00:00 UTC � Each provider attempt counts</small>
            </div>
          )}
          <p className="fine">
            <ShieldCheck />{" "}
            {demo && !publicGeneration
              ? "Public demo · No history saved. Use non-sensitive examples."
              : demo && !quota
                ? "Comparison only. Free answers are currently unavailable."
                : "Generate sends your prompt to OpenRouter and a free provider. Avoid sensitive data."}
          </p>
          {error && <p role="alert">{error}</p>}
        </section>
        {d ? (
          <Recommendation d={d} />
        ) : (
          <section className="waiting">
            <Waypoints />
            <h2>
              {busy
                ? "Evaluating 11 candidates…"
                : "Ready for a recommendation"}
            </h2>
            <p>
              {mode === "saver" && !session
                ? "Select or create a session."
                : demo
                  ? "Compare the estimates for your prompt."
                  : "Preview the estimates or route this prompt."}
            </p>
          </section>
        )}
      </div>
      {(!demo || publicGeneration) && (
        <Answer
          capability={capability}
          onQuota={(quota) => setCapability({ enabled: true, quota })}
          refreshQuota={refreshQuota}
          slot={actionSlot}
          key={revision}
          payload={payload}
          allowed={allowed}
          busy={busy}
          setBusy={B}
          onRoute={(decision) => {
            D(decision);
            if (demo && decision) remember(decision);
            E("");
          }}
        />
      )}
      {mode === "saver" && !busy && editor && (
        <SessionEditor
          sessions={sessions}
          change={(id) => {
            change(id);
            U(false);
            D(undefined);
            resetAnswer((v) => v + 1);
          }}
        />
      )}
      {d && (
        <>
          <div className="resultlabel">
            <span>{d.id ? "Logged decision" : "Preview · not logged"}</span>{" "}
            Historical cost estimates · no provider call
          </div>
          <Predictions d={d} />
        </>
      )}
    </>
  );
}

function App() {
  const demo = deployment === "demo";
  const visible = (i: number) => i >= 0 && (!demo || [1, 2, 3].includes(i));
  const [dark, setDark] = useState(localStorage.theme === "dark");
  useEffect(() => {
    document.documentElement.dataset.theme = dark ? "dark" : "light";
    localStorage.theme = dark ? "dark" : "light";
  }, [dark]);
  const initial = nav.findIndex(
    (x) => x[0] === decodeURIComponent(location.hash.slice(1)),
  );
  const [page, set] = useState(!visible(initial) ? 1 : initial),
    [menu, toggle] = useState(false),
    [epoch, update] = useState(0);
  const [sessions, S] = useState<Session[]>([]),
    [sid, choose] = useState(localStorage.session || ""),
    [stats, A] = useState<Stats>(),
    [items, I] = useState<Decision[]>([]);
  const [models, O] = useState<Model[]>([]),
    [research, R] = useState<Research>(),
    [status, H] = useState("Connecting"),
    [error, E] = useState("");
  const refresh = () => update((x) => x + 1);
  function change(id: string) {
    localStorage.session = id;
    choose(id);
    refresh();
  }
  useEffect(() => {
    window.onhashchange = () => {
      const i = nav.findIndex(
        (x) => x[0] === decodeURIComponent(location.hash.slice(1)),
      );
      set(!visible(i) ? 1 : i);
      toggle(false);
      window.scrollTo(0, 0);
    };
  }, []);
  useEffect(() => {
    let current = true;
    E("");
    async function load() {
      try {
        const health = await api<{ status: string }>("/health");
        if (!current) return;
        H(health.status);
        const s = demo ? [] : await api<Session[]>("/api/sessions");
        if (current) S(s);
        if (page === 0) A(await api<Stats>("/api/analytics"));
        if (page === 2) O(await api<Model[]>("/api/models"));
        if (page === 3) R(await api<Research>("/api/research/results"));
        if (!demo && [0, 2, 4].includes(page)) {
          const rows: Decision[] = [];
          const limit = page === 4 ? 200 : 5;
          while (current) {
            const batch = await api<Decision[]>(
              "/api/history?limit=" + limit + "&offset=" + rows.length,
            );
            rows.push(...batch);
            if (batch.length < limit || page !== 4) break;
          }
          if (current) I(rows);
        }
      } catch (e) {
        if (current) {
          H("Offline");
          E((e as Error).message);
        }
      }
    }
    load();
    return () => {
      current = false;
    };
  }, [page, epoch]);
  return (
    <>
      <aside className={menu ? "open" : ""}>
        <a className="brand" href="#Playground">
          <span>
            <svg viewBox="0 0 32 32" fill="none" aria-hidden="true">
              <path
                d="M4 16H10C16 16 16 6 22 6H28M10 16C16 16 16 26 22 26H28M18 16H28"
                stroke="currentColor"
                strokeWidth="3"
                strokeLinecap="round"
              />
              {[
                [4, 16],
                [27, 6],
                [27, 16],
                [27, 26],
              ].map(([x, y]) => (
                <circle key={y + x} cx={x} cy={y} r="3.5" fill="currentColor" />
              ))}
            </svg>
          </span>
          ModelRoute
        </a>
        <small>{demo ? "Public demo" : "Workspace"}</small>
        {nav.map(
          ([name, Icon], i) =>
            visible(i) && (
              <a
                key={name}
                href={"#" + name}
                aria-current={page === i ? "page" : undefined}
                className={page === i ? "active" : ""}
                onClick={() => toggle(false)}
              >
                <Icon />
                {name}
              </a>
            ),
        )}
        <div className="foot">
          <a
            href={deployment === "local" ? "/docs" : "/api/card"}
            target="_blank"
          >
            <BookOpen /> {deployment === "local" ? "API docs" : "Model card"}{" "}
            <ArrowUpRight className="ml-auto" />
          </a>
          <div className="engine">
            <Cpu />
            <div>
              <b>
                {deployment === "local" ? "Local inference" : "Frozen router"}
              </b>
              <p>Phase 7 · RouterBench</p>
            </div>
          </div>
        </div>
      </aside>
      {menu && (
        <button
          aria-label="Close menu"
          className="shade"
          onClick={() => toggle(false)}
        />
      )}
      <main>
        <header>
          <button
            className="mobile"
            aria-label="Menu"
            onClick={() => toggle(!menu)}
          >
            {menu ? <X /> : <Menu />}
          </button>
          <span className="crumb">
            <PanelLeft /> {demo ? "Public demo" : "Workspace"}
          </span>
          <ChevronRight />
          <b>{nav[page][0]}</b>
          <div className="ml-auto flex gap-4 items-center">
            <span className={status === "ready" ? "ready" : "muted"}>
              <i />
              {status === "ready" ? "API online" : status}
            </span>
            <button
              aria-label={dark ? "Light mode" : "Dark mode"}
              title="Switch theme"
              onClick={() => setDark(!dark)}
            >
              {dark ? <Sun /> : <Moon />}
            </button>
            <button aria-label="Refresh" onClick={refresh}>
              <RefreshCw />
            </button>
          </div>
        </header>
        <article>
          <div className="pagehead">
            <div>
              <h1>{page === 1 ? "Routing Playground" : nav[page][0]}</h1>
              <p className="subtitle">
                {demo && page === 2
                  ? "Historical candidates and your latest preview."
                  : nav[page][2]}
              </p>
            </div>
            {demo && page === 1 ? (
              <a href="#Research Lab">
                <FlaskConical />
                Research Lab
              </a>
            ) : page === 1 ? (
              <a href="#Request History">
                <HistoryIcon /> View history
              </a>
            ) : (
              page !== 5 && (
                <a href="#Playground">
                  <Workflow /> Open playground
                </a>
              )
            )}
          </div>
          {error && (
            <p role="alert">
              {error} <button onClick={refresh}>Retry</button>
            </p>
          )}
          {page === 1 ? (
            <Playground
              demo={demo}
              remember={(d) => I([d])}
              {...{ sessions, sid, change, refresh }}
            />
          ) : page === 0 && stats ? (
            <Overview {...{ stats, sessions, items }} />
          ) : page === 2 ? (
            <Explorer models={models} last={items[0]} />
          ) : page === 3 && research ? (
            <Lab r={research} />
          ) : page === 4 ? (
            <History items={items} />
          ) : page === 5 ? (
            <Settings {...{ sessions, change }} preferences={refresh} />
          ) : (
            !error && <p>Loading…</p>
          )}
        </article>
      </main>
    </>
  );
}
const root = createRoot(document.getElementById("root")!);
async function boot() {
  try {
    const health = await api<{ mode: string; public_generation?: string }>(
      "/health",
    );
    if (!["local", "demo", "private"].includes(health.mode)) throw Error();
    publicGeneration =
      health.mode === "demo" && health.public_generation === "limited";
    configure(health.mode);
    root.render(<App />);
  } catch {
    root.render(
      <main>
        <p role="alert">
          Router unavailable. <button onClick={boot}>Retry</button>
        </p>
      </main>,
    );
  }
}
boot();
