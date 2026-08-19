"use client";

import { useMemo, useState } from "react";
import { Box, Calculator, ChartNoAxesCombined, X } from "lucide-react";
import { AttentionMatrix } from "@/features/attention/attention-matrix";
import { buildGraph } from "@/features/graph/graph-data";
import { ProbabilityList } from "@/features/sampling/probability-list";
import { MOCK_TOKENS } from "@/features/visualizer/mock-trace";
import { useVisualizerStore } from "@/stores/use-visualizer-store";
import { TensorSlice } from "./tensor-slice";

type Tab = "overview" | "tensor" | "matrix" | "calculation" | "statistics";

export function InspectorPanel() {
  const selectedNodeId = useVisualizerStore((state) => state.selectedNodeId);
  const expandedLayer = useVisualizerStore((state) => state.expandedLayer);
  const closeInspector = useVisualizerStore((state) => state.closeInspector);
  const [tab, setTab] = useState<Tab>("overview");
  const selected = useMemo(() => buildGraph(expandedLayer).nodes.find((node) => node.id === selectedNodeId), [expandedLayer, selectedNodeId]);

  if (!selected) return null;

  const isAttention = /scores|mask|softmax/.test(selected.id);
  const isProjection = /-q$|-k$|-v$|embeddings/.test(selected.id);
  const isSampling = selected.id === "sampling" || selected.id === "logits" || selected.id === "output";
  const tabs: Tab[] = ["overview"];
  if (selected.data.tensor || isProjection) tabs.push("tensor", "statistics");
  if (isAttention) tabs.push("matrix", "calculation");
  if (isSampling) tabs.push("calculation");

  return (
    <aside className="inspector-panel" aria-label="Detail inspector">
      <header className="inspector-header">
        <div><span>Detail inspector</span><strong>{selected.data.label}</strong></div>
        <button type="button" onClick={closeInspector} aria-label="Close inspector"><X size={16} /></button>
      </header>
      <div className="inspector-context">
        {selected.data.layer !== undefined && <span>Layer {selected.data.layer}</span>}
        <span>{selected.data.kind}</span>
        <span className={`provenance provenance--${selected.data.provenance}`}>{selected.data.provenance}</span>
      </div>
      <nav className="inspector-tabs" aria-label="Inspector sections">
        {tabs.map((item) => (
          <button type="button" className={tab === item ? "is-active" : ""} onClick={() => setTab(item)} key={item}>{item}</button>
        ))}
      </nav>
      <div className="inspector-body">
        {tab === "overview" && (
          <section className="inspector-section">
            <div className="section-icon"><Box size={16} /></div>
            <h3>{selected.data.eyebrow}</h3>
            <p>{selected.data.detail ?? "Inspect this point in the inference trace."}</p>
            {selected.data.metric && <div className="metric-callout"><span>Primary value</span><code>{selected.data.metric}</code></div>}
            {selected.id === "tokens" && (
              <div className="token-inspector-list">
                {MOCK_TOKENS.map((token) => <div key={token.id}><strong>{token.text}</strong><span>ID {token.id}</span><span>position {token.position}</span></div>)}
              </div>
            )}
            {selected.data.tensor && (
              <dl className="stats-grid">
                <div><dt>Shape</dt><dd>{selected.data.tensor.shape.join(" × ")}</dd></div>
                <div><dt>Dtype</dt><dd>{selected.data.tensor.dtype}</dd></div>
                <div><dt>Source</dt><dd>{selected.data.tensor.provenance}</dd></div>
                <div><dt>Device</dt><dd>CPU fixture</dd></div>
              </dl>
            )}
          </section>
        )}
        {tab === "tensor" && <TensorSlice />}
        {tab === "matrix" && <AttentionMatrix />}
        {tab === "statistics" && selected.data.tensor && (
          <section className="inspector-section">
            <div className="section-icon"><ChartNoAxesCombined size={16} /></div><h3>Tensor summary</h3>
            <dl className="stats-grid large">
              <div><dt>Minimum</dt><dd>{selected.data.tensor.min.toFixed(3)}</dd></div>
              <div><dt>Maximum</dt><dd>{selected.data.tensor.max.toFixed(3)}</dd></div>
              <div><dt>Mean</dt><dd>{selected.data.tensor.mean.toFixed(3)}</dd></div>
              <div><dt>L2 norm</dt><dd>{selected.data.tensor.norm.toFixed(3)}</dd></div>
            </dl>
          </section>
        )}
        {tab === "calculation" && isAttention && (
          <section className="calculation-view">
            <div className="section-icon"><Calculator size={16} /></div>
            <h3>Germany → capital</h3><p>Layer 14 · head 7 · fixture trace</p>
            <div className="formula-stack">
              <code>Q<sub>Germany</sub> · K<sub>capital</sub> = 4.864</code><span>dot product</span>
              <b>÷</b><code>√64 = 8</code><span>head scaling</span>
              <b>→</b><code>0.6080</code><span>scaled score · causal mask allows</span>
              <b>→</b><code>softmax(row) = 0.5800</code><span>attention probability</span>
            </div>
            <p className="data-note">The formula is exact; displayed numbers are deterministic fixture values and are never used in real trace mode.</p>
          </section>
        )}
        {tab === "calculation" && isSampling && <ProbabilityList />}
      </div>
    </aside>
  );
}
