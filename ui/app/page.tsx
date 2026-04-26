"use client";

import { useState } from "react";

const API = process.env.NEXT_PUBLIC_API ?? "http://localhost:8000";

type PolicyResponse = {
  recommended_action: number;
  expected_cost: number;
  frontier_position: number;
  newsvendor_qty?: number;
  ss_s?: number;
  ss_S?: number;
  ss_total_cost?: number;
  ss_fill_rate?: number;
  decision_aid_disclaimer: string;
};

export default function Home() {
  const [sku, setSku] = useState("SKU012");
  const [lambda, setLambda] = useState(20);
  const [holding, setHolding] = useState(1.0);
  const [stockout, setStockout] = useState(10.0);
  const [ordering, setOrdering] = useState(5.0);
  const [resp, setResp] = useState<PolicyResponse | null>(null);
  const [loading, setLoading] = useState(false);

  async function run() {
    setLoading(true);
    const res = await fetch(`${API}/policy`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        sku,
        demand_dist: { lambda },
        costs: { holding, stockout, ordering },
      }),
    });
    setResp(await res.json());
    setLoading(false);
  }

  return (
    <main className="min-h-screen p-8 max-w-4xl mx-auto">
      <h1 className="text-3xl font-bold">Inventory Policy Cockpit</h1>
      <p className="opacity-70 mb-6">
        Side-by-side: newsvendor closed-form, (s, S) heuristic, and the RL recommendation for one SKU.
      </p>

      <div className="grid grid-cols-1 sm:grid-cols-5 gap-4 mb-6">
        <Field label="SKU">
          <input value={sku} onChange={(e) => setSku(e.target.value)}
                 className="w-full border rounded px-2 py-1 font-mono" />
        </Field>
        <Field label={`Mean demand λ (${lambda})`}>
          <input type="range" min={1} max={80} value={lambda}
                 onChange={(e) => setLambda(parseInt(e.target.value))} className="w-full" />
        </Field>
        <Field label={`Holding (${holding.toFixed(1)})`}>
          <input type="range" min={0.1} max={5} step={0.1} value={holding}
                 onChange={(e) => setHolding(parseFloat(e.target.value))} className="w-full" />
        </Field>
        <Field label={`Stockout (${stockout.toFixed(0)})`}>
          <input type="range" min={1} max={50} value={stockout}
                 onChange={(e) => setStockout(parseFloat(e.target.value))} className="w-full" />
        </Field>
        <Field label={`Ordering (${ordering.toFixed(0)})`}>
          <input type="range" min={0} max={20} value={ordering}
                 onChange={(e) => setOrdering(parseFloat(e.target.value))} className="w-full" />
        </Field>
      </div>

      <button onClick={run} disabled={loading}
              className="rounded-xl px-4 py-2 bg-black text-white disabled:opacity-50">
        {loading ? "Computing..." : "Compute policy"}
      </button>

      {resp && (
        <>
          <div className="mt-8 grid grid-cols-3 gap-4">
            <Stat label="Recommended order" value={String(resp.recommended_action)} />
            <Stat label="Expected per-period cost" value={resp.expected_cost.toFixed(2)} />
            <Stat label="Frontier position" value={(resp.frontier_position * 100).toFixed(0) + "%"} />
          </div>

          <div className="mt-6 rounded-2xl border p-4">
            <div className="text-xs uppercase opacity-60 mb-3">Policy comparison</div>
            <ComparisonChart
              newsvendor={resp.newsvendor_qty ?? 0}
              ss={resp.ss_S != null && resp.ss_s != null ? resp.ss_S - resp.ss_s : 0}
              rl={resp.recommended_action}
            />
            <div className="grid grid-cols-3 mt-3 text-sm gap-2">
              <Mini label="Newsvendor Q*" value={resp.newsvendor_qty} />
              <Mini label="(s, S) gap" value={resp.ss_S != null && resp.ss_s != null ? `${resp.ss_s} → ${resp.ss_S}` : "–"} />
              <Mini label="(s, S) fill rate" value={resp.ss_fill_rate != null ? (resp.ss_fill_rate * 100).toFixed(1) + "%" : "–"} />
            </div>
          </div>

          <p className="mt-6 text-xs opacity-60 italic">{resp.decision_aid_disclaimer}</p>
        </>
      )}
    </main>
  );
}

function Field({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="rounded-2xl border p-3">
      <div className="text-xs uppercase tracking-wide opacity-60 mb-2">{label}</div>
      {children}
    </div>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-2xl border p-4">
      <div className="text-xs uppercase tracking-wide opacity-60">{label}</div>
      <div className="text-2xl font-semibold mt-1">{value}</div>
    </div>
  );
}

function Mini({ label, value }: { label: string; value: any }) {
  return (
    <div className="text-sm">
      <div className="opacity-60">{label}</div>
      <div className="font-semibold">{value ?? "–"}</div>
    </div>
  );
}

function ComparisonChart({ newsvendor, ss, rl }: { newsvendor: number; ss: number; rl: number }) {
  const max = Math.max(newsvendor, ss, rl, 1);
  const Bar = ({ label, value, color }: { label: string; value: number; color: string }) => (
    <div className="flex items-center gap-3">
      <div className="w-32 text-sm">{label}</div>
      <div className="flex-1 h-5 bg-gray-100 rounded">
        <div className="h-5 rounded" style={{ width: `${(value / max) * 100}%`, background: color }} />
      </div>
      <div className="w-12 text-right text-sm">{value}</div>
    </div>
  );
  return (
    <div className="flex flex-col gap-2">
      <Bar label="Newsvendor Q*" value={newsvendor} color="#1f77b4" />
      <Bar label="(s, S) order qty" value={ss} color="#2ca02c" />
      <Bar label="RL recommendation" value={rl} color="#d62728" />
    </div>
  );
}
