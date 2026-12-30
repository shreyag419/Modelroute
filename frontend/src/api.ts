export const modes = {
  balanced: "Balanced",
  maximum: "Maximum Quality",
  saver: "Budget Saver",
};
export type Mode = keyof typeof modes;
export type Session = {
  id: string;
  horizon: number;
  total_usd: number;
  cap: number;
  count: number;
  remaining: number;
  estimated: number;
  observed: number | null;
  settled: number;
  dual: number;
  multiplier: number;
};
export type Candidate = {
  model: string;
  quality: number;
  expected: number;
  q90: number;
  bound: number;
  score: number;
  feasible: boolean | null;
};
export type Decision = {
  id: string | null;
  timestamp: string;
  policy: Mode;
  selected: Candidate | null;
  candidates: Candidate[];
  reason: string | null;
  factors: string[];
  warnings: string[];
  latency_ms: number;
  observed_usd: number | null;
  cap: number | null;
  session: Session | null;
};
export type Stats = {
  count: number;
  estimated: number;
  observed: number | null;
  latency: number;
  abstention: number;
  models: Record<string, number>;
  policies: Record<Mode, number>;
};
export type Model = {
  model: string;
  quality: number;
  cost: number;
  availability: string;
};
export type Research = Record<string, Record<string, string>[]>;
export async function api<T>(path: string, body?: unknown): Promise<T> {
  let id = localStorage.getItem("workspace");
  if (!id) {
    id = crypto.randomUUID();
    localStorage.setItem("workspace", id);
  }
  const res = await fetch(path, {
    headers: { "X-Workspace": id, "Content-Type": "application/json" },
    method: body ? "POST" : "GET",
    body: body ? JSON.stringify(body) : undefined,
  });
  const obj = await res.json().catch(() => null);
  if (!res.ok || !obj)
    throw new Error(
      obj?.detail || "API unavailable. Check the local services.",
    );
  return obj;
}
export const money = (n: number | null, d = 4) =>
  n == null ? "—" : "$" + n.toFixed(d);
export const pct = (n: number) => (100 * n).toFixed(1) + "%";
export const short = (name: string) => name.split("/").pop()!;
export const purple = "#5948d9";
export const teal = "#0e8a79";
