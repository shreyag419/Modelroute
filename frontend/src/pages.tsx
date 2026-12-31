import { ModelMark } from "./components";
import { Gauge, Clock3, Receipt, Wallet, ArrowRightLeft } from "lucide-react";
import { useEffect, useState } from "react";
import {
  Download,
  ExternalLink,
  Search,
  Database,
  ShieldCheck,
} from "lucide-react";
import {
  BarChart,
  Bar,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
  Legend,
} from "recharts";
import {
  api,
  Decision,
  Mode,
  modes,
  Model,
  money,
  pct,
  purple,
  Research,
  Session,
  short,
  Stats,
  teal,
} from "./api";
import {
  ModeSelect,
  Predictions,
  Recommendation,
  SessionEditor,
  Spend,
} from "./components";

export function History({
  items,
  recent = false,
}: {
  items: Decision[];
  recent?: boolean;
}) {
  const [query, Q] = useState(""),
    [filter, F] = useState(""),
    [selected, S] = useState<Decision>();
  const rows = items.filter(
    (x) =>
      (!filter || x.policy === filter || (filter === "skip" && !x.selected)) &&
      [x.id, x.selected?.model, x.policy, x.timestamp, x.session?.id]
        .join(" ")
        .toLowerCase()
        .includes(query.toLowerCase()),
  );
  function download() {
    const data = [
      [
        "id",
        "time",
        "policy",
        "model",
        "quality",
        "expected_usd",
        "observed_usd",
        "latency_ms",
        "abstained",
      ],
      ...rows.map((x) => [
        x.id,
        x.timestamp,
        x.policy,
        x.selected?.model,
        x.selected?.quality,
        x.selected ? x.selected.expected / 1000 : 0,
        x.observed_usd,
        x.latency_ms,
        !x.selected,
      ]),
    ];
    const link = document.createElement("a");
    link.href = URL.createObjectURL(
      new Blob([data.map((r) => r.join(",")).join("\n")], { type: "text/csv" }),
    );
    link.download = "modelroute-history.csv";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }
  return (
    <>
      <section className="tablebox">
        <div className="between">
          <h2>
            {recent ? "Recent decisions" : "Routing log"} <em>{rows.length}</em>
          </h2>
          {!recent && (
            <button disabled={!rows.length} onClick={download}>
              <Download /> CSV
            </button>
          )}
        </div>
        {!recent && (
          <div className="flex gap-3 my-4 items-center">
            <Search />
            <input
              aria-label="Search history"
              placeholder="Search model, ID or date"
              value={query}
              onChange={(e) => Q(e.target.value)}
            />
            <select
              aria-label="Filter history"
              className="max-w-44"
              value={filter}
              onChange={(e) => F(e.target.value)}
            >
              <option value="">All policies</option>
              {Object.entries(modes).map(([k, v]) => (
                <option key={k} value={k}>
                  {v}
                </option>
              ))}
              <option value="skip">Abstained</option>
            </select>
          </div>
        )}
        {rows.length ? (
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  {[
                    "Timestamp",
                    "Policy",
                    "Selection",
                    "Quality",
                    "Estimated USD",
                    "Observed USD",
                    "Latency",
                  ].map((k) => (
                    <th key={k}>{k}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.map((x) => (
                  <tr key={x.id}>
                    <td>
                      <button className="textbtn" onClick={() => S(x)}>
                        {new Date(x.timestamp).toLocaleString()}
                      </button>
                    </td>
                    <td>{modes[x.policy]}</td>
                    <td>
                      {x.selected ? short(x.selected.model) : "Abstained"}
                    </td>
                    <td>{x.selected ? pct(x.selected.quality) : "—"}</td>
                    <td>{money((x.selected?.expected || 0) / 1000, 7)}</td>
                    <td>{money(x.observed_usd, 7)}</td>
                    <td>{x.latency_ms.toFixed(1)} ms</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="empty">
            {items.length
              ? "No matching requests."
              : "No decisions yet. Route a prompt in the playground to begin."}
          </p>
        )}
      </section>
      {selected && (
        <>
          <div className="between">
            <b>Decision {selected.id}</b>
            <button onClick={() => S(undefined)}>Close</button>
          </div>
          <Recommendation d={selected} />
          <Predictions d={selected} />
        </>
      )}
    </>
  );
}
export function Overview({
  stats: s,
  items,
  sessions,
}: {
  stats: Stats;
  items: Decision[];
  sessions: Session[];
}) {
  return (
    <>
      <section className="stats">
        {Object.entries({
          "Total requests": s.count,
          "Estimated spend": money(s.estimated, 6),
          "Observed spend": money(s.observed, 6),
          "Mean latency": s.count ? s.latency.toFixed(1) + " ms" : "—",
          Abstentions: s.count ? pct(s.abstention) : "—",
        }).map(([k, v], i) => (
          <div key={k}>
            <p>
              {
                [
                  <ArrowRightLeft />,
                  <Wallet />,
                  <Receipt />,
                  <Clock3 />,
                  <Gauge />,
                ][i]
              }{" "}
              {k}
            </p>
            <h3>{v}</h3>
          </div>
        ))}
      </section>
      <div className="two">
        {[s.models, s.policies].map((map, i) => (
          <section key={i}>
            <h2>{i ? "Policy usage" : "Model selections"}</h2>
            {Object.keys(map).length ? (
              <ResponsiveContainer
                width="100%"
                height={Math.max(180, Object.keys(map).length * 32)}
              >
                <BarChart
                  layout="vertical"
                  data={Object.entries(map).map(([k, v]) => ({
                    name: i ? modes[k as Mode] : short(k),
                    requests: v,
                  }))}
                >
                  <XAxis type="number" allowDecimals={false} />
                  <YAxis type="category" dataKey="name" width={130} />
                  <Tooltip />
                  <Bar
                    dataKey="requests"
                    fill={i ? teal : purple}
                    barSize={16}
                    radius={3}
                  />
                </BarChart>
              </ResponsiveContainer>
            ) : (
              <p className="empty">Waiting for routing activity</p>
            )}
          </section>
        ))}
      </div>
      <section>
        <h2>Session utilization</h2>
        {sessions.length ? (
          sessions.map((x) => <Spend session={x} key={x.id} />)
        ) : (
          <p>No budget sessions created.</p>
        )}
      </section>
      <History items={items.slice(0, 5)} recent />
    </>
  );
}
export function Explorer({
  models,
  last,
}: {
  models: Model[];
  last?: Decision;
}) {
  return (
    <>
      <section>
        <h2>
          <Database /> RouterBench candidates
        </h2>
        <p>
          Phase 1 snapshot averages across all tasks. Historical model versions
          and USD per 1K are not live offers. Availability is unverified for
          every model.
        </p>
        <div className="scroll">
          <table>
            <thead>
              <tr>
                <th>Identifier</th>
                <th>Mean credit</th>
                <th>Mean cost</th>
                <th>Latest prediction</th>
                <th>Expected</th>
                <th>Q90</th>
              </tr>
            </thead>
            <tbody>
              {models.map((m) => {
                const x = last?.candidates.find((a) => a.model === m.model);
                return (
                  <tr key={m.model}>
                    <td>
                      <ModelMark model={m.model} />
                      {m.model}
                    </td>
                    <td>{pct(m.quality)}</td>
                    <td>{money(m.cost)}</td>
                    <td>{x ? pct(x.quality) : "—"}</td>
                    <td>{x ? money(x.expected) : "—"}</td>
                    <td>{x ? money(x.q90) : "—"}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p>
          {last
            ? "Latest comparison · " + modes[last.policy]
            : "Open the playground to compare predictions."}{" "}
          Task mix, language and prompt format can change rankings.
        </p>
      </section>
    </>
  );
}
function Grid({ data, cols }: { data: Research[string]; cols: string[] }) {
  return (
    <div className="scroll">
      <table>
        <thead>
          <tr>
            {cols.map((k) => (
              <th key={k}>{k.replaceAll("_", " ") || "Policy"}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {data.map((v, i) => (
            <tr key={i}>
              {cols.map((k) => (
                <td key={k}>
                  {v[k] && Number.isFinite(+v[k])
                    ? Number(v[k]).toFixed(k === "cost" ? 6 : 5)
                    : v[k]}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
export function Lab({ r }: { r: Research }) {
  const [step, advance] = useState(10);
  const current = r.replay[step - 1];
  const [work, W] = useState("math"),
    [limit, L] = useState("standard");
  const final = r.summary.filter(
    (x) => x.workload === "stationary" && x.limit === "standard",
  );
  const curve = final
    .filter((x) => x.frontier === "True")
    .map((x) => ({
      cost: +x.usd_per_1000,
      quality: +x.quality_per_request,
      policy: x.policy,
    }))
    .sort((a, b) => a.cost - b.cost);
  const windows = r.windows
    .filter((x) => x.policy === "budget")
    .map((x) => ({
      end: +x.end,
      LinUCB: +x.coverage,
      Joint: +x.joint,
      Q90: +r.windows.find((y) => y.policy === "q90" && y.end === x.end)!
        .coverage,
    }));
  return (
    <>
      <section>
        <h2>07 · Locked decisions</h2>
        <p>
          Archived evaluation only. Adaptive LinUCB failed both shift tests and
          spent more. It is experimental and cannot route live prompts.
        </p>
        <Grid
          data={r.decisions}
          cols={["mode", "policy", "evidence", "spend", "accepted"]}
        />
      </section>
      <div className="two">
        <section>
          <h2>Quality frontier</h2>
          <p>Frozen stationary · historical USD / 1K</p>
          <ResponsiveContainer height={250} width="100%">
            <LineChart data={curve}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis type="number" dataKey="cost" />
              <YAxis domain={[0.25, 0.85]} width={40} />
              <Tooltip labelFormatter={(_, v) => v[0]?.payload?.policy} />
              <Line dataKey="quality" stroke={purple} strokeWidth={2} />
            </LineChart>
          </ResponsiveContainer>
        </section>
        <section>
          <h2>Cost coverage under shift</h2>
          <p>Math from 901–1,800 · simultaneous coverage fell to zero</p>
          <ResponsiveContainer height={250} width="100%">
            <LineChart data={windows}>
              <XAxis dataKey="end" />
              <YAxis width={40} />
              <Tooltip />
              <Legend />
              {["LinUCB", "Q90", "Joint"].map((k, i) => (
                <Line
                  key={k}
                  dataKey={k}
                  stroke={[purple, teal, "#b97022"][i]}
                  dot={false}
                  strokeWidth={2}
                />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </section>
      </div>
      <section>
        <h2>Phase 7 comparisons</h2>
        <Grid
          data={final}
          cols={[
            "policy",
            "quality_per_request",
            "usd_per_1000",
            "service",
            "cap_rate",
            "frontier",
          ]}
        />
        <h2>Paired 95% intervals</h2>
        <p>
          Prompt-group bootstrap for stationary and seed intervals for abrupt.
          Holm-adjusted tests use the locked margins.
        </p>
        <Grid
          data={r.tests.map((x) =>
            x.workload === "abrupt"
              ? { ...x, low: x.seed_low, high: x.seed_high }
              : x,
          )}
          cols={["left", "right", "margin", "effect", "low", "high", "holm"]}
        />
      </section>
      <section>
        <h2>06 · Development replay</h2>
        <p>
          Explore recorded five-seed offline simulations. LinUCB is the
          experimental budget policy. Recovery is measured in arrivals on abrupt
          streams only.
        </p>
        <div className="two my-4">
          <label>
            Workload
            <select value={work} onChange={(e) => W(e.target.value)}>
              {["math", "stationary", "abrupt", "gradual", "grouped"].map(
                (x) => (
                  <option key={x}>{x}</option>
                ),
              )}
            </select>
          </label>
          <label>
            Constraint
            <select value={limit} onChange={(e) => L(e.target.value)}>
              <option>standard</option>
              <option>tight</option>
            </select>
          </label>
        </div>
        <Grid
          data={r.simulation.filter(
            (x) => x.workload === work && x.budget === limit,
          )}
          cols={[
            "policy",
            "quality_per_request",
            "usd_per_1000",
            "coverage",
            "breach",
            "into_math",
          ]}
        />
        {current && (
          <>
            <h2>Step through a development shift</h2>
            <p>
              Recorded LinUCB run · seed 17 · standard budget · 100-request
              blocks
            </p>
            <label>
              Arrivals {+current.end - 99}–{current.end} ·{" "}
              {step > 9 && step <= 18 ? "Math shift" : "Ordinary traffic"}
              <input
                type="range"
                min="1"
                max={r.replay.length}
                value={step}
                onChange={(e) => advance(+e.target.value)}
              />
            </label>
            <p>
              Credit {pct(+current.quality / 100)} · Served {current.served} ·
              Cost {money(+current.cost / 1000, 6)} · Coverage{" "}
              {pct(+current.covered / +current.served)} · Exploration{" "}
              {pct(+current.explore / 100)}
            </p>
          </>
        )}
      </section>
      <section>
        <h2>05 · All-model cost coverage</h2>
        <Grid data={r.calibration} cols={["method", "scope", "coverage"]} />
        <h2>03–04 · Validation routers</h2>
        <Grid
          data={[...r.ridge, ...r.rank]}
          cols={["policy", "quality", "cost", "regret"]}
        />
        <h2>02 · Training prompt lengths</h2>
        <Grid
          data={r.distribution}
          cols={["count", "mean", "min", "50%", "max"]}
        />
        <h2>01 · Descriptive held-out baselines</h2>
        <p>
          USD per request. These summaries were visible before Phase 7. The
          frozen test is consumed.
        </p>
        <Grid data={r.baseline} cols={["", "quality", "cost"]} />
      </section>
    </>
  );
}
export function Settings({
  sessions,
  change,
  preferences,
}: {
  sessions: Session[];
  change: (id: string) => void;
  preferences: () => void;
}) {
  const [mode, M] = useState<Mode>(localStorage.mode || "balanced"),
    [cap, C] = useState(localStorage.cap || "1"),
    [message, B] = useState("");
  const [versions, V] = useState<Record<string, string>>({});
  useEffect(() => {
    api<Record<string, string>>("/api/versions")
      .then(V)
      .catch(() => B("Version information unavailable"));
  }, []);
  return (
    <>
      <section>
        <h2>Playground defaults</h2>
        <div className="two my-4">
          <ModeSelect mode={mode} onChange={M} />
          <label>
            Balanced cap · USD / 1K
            <input
              type="number"
              min="0"
              max="100"
              value={cap}
              onChange={(e) => C(e.target.value)}
            />
          </label>
        </div>
        <button
          disabled={!cap || +cap < 0 || +cap > 100}
          className="primary"
          onClick={() => {
            localStorage.mode = mode;
            localStorage.cap = cap;
            preferences();
            B("Defaults saved");
          }}
        >
          Save preferences
        </button>{" "}
        {message}
      </section>
      <SessionEditor sessions={sessions} change={change} />
      <section>
        <h2>
          <ShieldCheck /> Privacy & evaluation limits
        </h2>
        <p>
          Prompt logging is off and cannot be enabled here. This browser stores
          a private workspace key and preferences. Clearing it loses access to
          this history. Only explicit answer requests send prompts to OpenRouter
          and its providers. SQLite stores recommendations, costs and session
          state.
        </p>
        <p>
          Historical RouterBench estimates cannot guarantee billing. The frozen
          test is consumed. Offline adaptation failed acceptance and all-model
          bounds failed during mathematics shift.
        </p>
        <div className="flex gap-4 my-4">
          <a href="/api/versions" target="_blank">
            Artifact hashes <ExternalLink />
          </a>
          <a href="/api/card" target="_blank">
            Model card <ExternalLink />
          </a>
        </div>
        <h2>Artifact fingerprints</h2>
        {Object.entries(versions).map(([k, v]) => (
          <div key={k} className="line">
            <b>{k}</b>
            <code>{v}</code>
          </div>
        ))}
      </section>
    </>
  );
}
