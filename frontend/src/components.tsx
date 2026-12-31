import { useState } from "react";
import {
  CartesianGrid,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  Cell,
} from "recharts";
import {
  Check,
  Clock3,
  Waypoints,
  Copy,
  CircleCheck,
  Ban,
  ArrowUpDown,
  Scale,
  Coins,
  TrendingUp,
  Info,
  Plus,
  RotateCcw,
} from "lucide-react";
import {
  api,
  deployment,
  modes,
  Mode,
  money,
  pct,
  short,
  Candidate,
  Decision,
  Session,
  purple,
  teal,
} from "./api";

export function ModeSelect({
  mode,
  onChange,
}: {
  mode: Mode;
  onChange: (m: Mode) => void;
}) {
  return (
    <label>
      Routing policy
      <select value={mode} onChange={(e) => onChange(e.target.value as Mode)}>
        {Object.entries(modes)
          .filter(([key]) => deployment !== "demo" || key !== "saver")
          .map(([k, v]) => (
            <option key={k} value={k}>
              {v}
            </option>
          ))}
      </select>
    </label>
  );
}
export function SessionEditor({
  sessions,
  change,
}: {
  sessions: Session[];
  change: (id: string) => void;
}) {
  const [error, setError] = useState(""),
    [busy, setBusy] = useState(false);
  const [horizon, H] = useState("100"),
    [total, T] = useState("0.015"),
    [cap, C] = useState("0.5");
  async function save(id?: string) {
    if (
      id &&
      !confirm(
        "Start a new budget window? Previous decisions will remain in history.",
      )
    )
      return;
    setBusy(true);
    setError("");
    try {
      const s = await api<Session>(
        id ? "/api/sessions/" + id + "/reset" : "/api/sessions",
        id ? {} : { horizon: +horizon, total_usd: +total, cap: +cap },
      );
      change(s.id);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  return (
    <section>
      <h2>Budget sessions</h2>
      <p>
        Set a total in USD for a fixed number of requests. The cap is quoted per
        1,000. Estimated charges count until reconciled.
      </p>
      <div className="grid sm:grid-cols-3 gap-3 my-4">
        <label>
          Requests
          <input
            type="number"
            value={horizon}
            onChange={(e) => H(e.target.value)}
          />
        </label>
        <label>
          Total USD
          <input
            type="number"
            step="any"
            value={total}
            onChange={(e) => T(e.target.value)}
          />
        </label>
        <label>
          Cap / 1K
          <input
            type="number"
            step="any"
            value={cap}
            onChange={(e) => C(e.target.value)}
          />
        </label>
      </div>
      <button className="primary" disabled={busy} onClick={() => save()}>
        <Plus /> Create session
      </button>
      {error && <p role="alert">{error}</p>}
      {sessions.map((s) => (
        <div className="line" key={s.id}>
          <div>
            <strong>{s.id.slice(0, 8)}</strong> · {s.count}/{s.horizon} ·{" "}
            {money(s.remaining, 6)} left
            <p>
              Estimated {money(s.estimated, 6)} · Observed{" "}
              {money(s.observed, 6)} · {s.settled} settled
            </p>
          </div>
          <button disabled={busy} onClick={() => save(s.id)}>
            <RotateCcw /> Reset
          </button>
        </div>
      ))}
    </section>
  );
}
function RouteArt() {
  return (
    <svg
      className="route-art"
      aria-hidden="true"
      viewBox="0 0 205 88"
      fill="none"
    >
      {Array.from({ length: 21 }, (_, i) => (
        <path
          key={i}
          d={`M0 ${34 + i * 2.5} C65 ${77 - i * 3}, 84 ${-38 + i * 6}, 127 ${32 + i * 2} S190 ${92 - i * 6},230 ${25 + i * 4}`}
          stroke="currentColor"
          opacity={0.18 + i * 0.022}
          strokeWidth=".9"
        />
      ))}
    </svg>
  );
}

export function ModelMark({ model }: { model: string }) {
  const [code, color] = model.includes("gpt")
    ? ["G", "#00866f"]
    : model.includes("claude")
      ? ["C", "#c06539"]
      : model.includes("llama")
        ? ["L", "#467ad5"]
        : model.includes("mistral")
          ? ["M", "#c88719"]
          : [model[0], "#7458c8"];
  return (
    <span className="mark" style={{ background: color }} aria-hidden="true">
      {code}
    </span>
  );
}

export function Recommendation({ d }: { d: Decision }) {
  const c = d.selected;
  const [copied, setCopied] = useState(false);
  async function copy() {
    if (!c) return;
    try {
      await navigator.clipboard.writeText(c.model);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      window.prompt("Copy model ID", c.model);
    }
  }
  return (
    <section className="recommend" aria-live="polite">
      <div className="between">
        <h2>
          <Waypoints /> Recommendation
        </h2>
        <span className="muted flex items-center gap-1">
          <Clock3 />
          {d.latency_ms.toFixed(1)} ms
        </span>
      </div>
      <div className="hero">
        <div className="hero-top">
          <RouteArt />
          <small>
            {c ? <CircleCheck /> : <Ban />}
            {c ? "SELECTED MODEL" : "ABSTENTION"}
          </small>
          <div className="model-name">
            <h3>{c ? short(c.model) : d.reason}</h3>
            {c && (
              <button
                onClick={copy}
                title="Copy model ID"
                aria-label={copied ? "Copied" : "Copy model ID"}
              >
                {copied ? <Check /> : <Copy />}
              </button>
            )}
          </div>
        </div>
        {c && (
          <div className="metrics">
            {[
              ["Predicted quality", pct(c.quality)],
              ["Expected / 1K", money(c.expected)],
              ["Q90 / 1K", money(c.q90)],
            ].map(([k, v]) => (
              <div key={k}>
                <p>{k}</p>
                <strong>{v}</strong>
              </div>
            ))}
          </div>
        )}
      </div>
      <div className="between">
        <b>Decision factors</b>
        <span className={c?.feasible ? "ok" : "muted"}>
          {c?.feasible ? "Fits cap estimate" : c ? "Unconstrained" : "No route"}
        </span>
      </div>
      {d.factors.map((t) => (
        <div key={t} className="factor">
          <Check />
          {t}
        </div>
      ))}
      {d.session && <p>Session · {money(d.session.remaining, 6)} remaining</p>}
      <div className="note">
        <Info />
        {d.warnings.join(" ")}
      </div>
    </section>
  );
}
export function Tradeoff({
  rows,
  winner,
}: {
  rows: Candidate[];
  winner?: string;
}) {
  return (
    <section>
      <h2>
        <TrendingUp /> Cost vs. quality
      </h2>
      <p>Expected USD / 1K · square root scale</p>
      <ResponsiveContainer width="100%" height={265}>
        <ScatterChart margin={{ left: -10, right: 18, top: 20, bottom: 4 }}>
          <CartesianGrid strokeDasharray="3 4" stroke="#e1e6ef" />
          <XAxis
            dataKey="expected"
            type="number"
            scale="sqrt"
            ticks={[0, 0.25, 1, 4, 9, 16, 25, 36, 49, 64, 81, 100].filter(
              (n) => n <= Math.max(...rows.map((x) => x.expected)),
            )}
            domain={[0, "dataMax"]}
            tickFormatter={(n) => "$" + n}
          />
          <YAxis
            dataKey="quality"
            type="number"
            domain={[0, 1]}
            tickFormatter={pct}
          />
          <Tooltip
            content={({ payload }) => {
              const x = payload?.[0]?.payload;
              return x ? (
                <div className="tip">
                  {short(x.model)}
                  <br />
                  {pct(x.quality)} · {money(x.expected)}
                </div>
              ) : null;
            }}
          />
          <Scatter data={rows} isAnimationActive={false}>
            {rows.map((a) => (
              <Cell
                key={a.model}
                fill={
                  a.model === winner
                    ? teal
                    : a.feasible === false
                      ? "#a5b0c3"
                      : purple
                }
              />
            ))}
          </Scatter>
        </ScatterChart>
      </ResponsiveContainer>
      <div className="legend">
        <span>Selected</span>
        <span>Candidate</span>
        <span>Above cap</span>
      </div>
    </section>
  );
}
export function Predictions({ d }: { d: Decision }) {
  const [order, sort] = useState<"score" | "expected" | "quality">("score");
  const rows = [...d.candidates].sort((a, b) =>
    order === "expected"
      ? a.expected - b.expected
      : order === "quality"
        ? b.quality - a.quality
        : Number(b.model === d.selected?.model) -
            Number(a.model === d.selected?.model) || b.score - a.score,
  );
  return (
    <div className="split">
      <section className="tablebox">
        <h2>
          <Scale /> Candidate comparison <em>{rows.length}</em>
        </h2>
        <div className="between">
          <p>Historical USD per 1,000 requests</p>
          <label className="sort">
            <ArrowUpDown />
            <select
              aria-label="Sort candidates"
              value={order}
              onChange={(e) => sort(e.target.value as typeof order)}
            >
              <option value="score">Route order</option>
              <option value="quality">Top quality</option>
              <option value="expected">Lowest cost</option>
            </select>
          </label>
        </div>
        <div className="scroll">
          <table className="candidates">
            <thead>
              <tr>
                <th>Model</th>
                <th>Quality</th>
                <th>Expected</th>
                <th>Q90</th>
                {d.policy === "saver" && <th>Adjusted</th>}
                <th>Cap</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((a) => (
                <tr
                  key={a.model}
                  className={a.model === d.selected?.model ? "winner" : ""}
                >
                  <td title={a.model}>
                    <ModelMark model={a.model} />
                    {short(a.model)}{" "}
                    {a.model === d.selected?.model && <Check />}
                  </td>
                  <td data-label="Quality">
                    <span className="bar">
                      <i style={{ width: pct(a.quality) }} />
                    </span>
                    {pct(a.quality)}
                  </td>
                  <td data-label="Expected">{money(a.expected)}</td>
                  <td data-label="Q90">{money(a.q90)}</td>
                  {d.policy === "saver" && (
                    <td data-label="Adjusted">{money(a.bound)}</td>
                  )}
                  <td>
                    <span
                      className={
                        a.feasible == null ? "" : a.feasible ? "pass" : "over"
                      }
                    >
                      {a.feasible == null ? "—" : a.feasible ? "Fits" : "Over"}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
      <Tradeoff rows={rows} winner={d.selected?.model} />
    </div>
  );
}
export function Spend({ session: s }: { session: Session }) {
  return (
    <div className="line">
      <div>
        <b>
          <Coins /> {s.id.slice(0, 8)}
        </b>{" "}
        · {s.count}/{s.horizon} requests
        <progress max={s.total_usd} value={s.total_usd - s.remaining} />
      </div>
      {money(s.remaining, 6)} left
    </div>
  );
}
