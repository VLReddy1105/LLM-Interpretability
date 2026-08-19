"use client";

import { useEffect, useRef } from "react";
import dynamic from "next/dynamic";
import {
  BrainCircuit,
  ChevronDown,
  CircleStop,
  Info,
  PanelLeftClose,
  Pause,
  Play,
  RotateCcw,
  StepForward,
} from "lucide-react";
import { InspectorPanel } from "@/features/inspector/inspector-panel";
import { MOCK_GENERATION } from "./mock-trace";
import { ModelNavigation } from "./model-navigation";
import { useVisualizerStore } from "@/stores/use-visualizer-store";

const InferenceCanvas = dynamic(
  () => import("@/features/graph/inference-canvas").then((module) => module.InferenceCanvas),
  { ssr: false, loading: () => <div className="canvas-loading">Preparing computation graph…</div> },
);

function Brand({ compact = false }: { compact?: boolean }) {
  const setView = useVisualizerStore((state) => state.setView);
  return (
    <button className={`brand-lockup ${compact ? "is-compact" : ""}`} type="button" onClick={() => setView("prompt")} aria-label="Return to prompt">
      <span className="brand-mark"><BrainCircuit size={18} strokeWidth={1.8} /></span>
      <span><strong>Traceform</strong><small>Interpretability workbench</small></span>
    </button>
  );
}

function Parameter({ label, value, min, max, step, onChange, format = (item) => String(item) }: { label: string; value: number; min: number; max: number; step: number; onChange: (value: number) => void; format?: (value: number) => string }) {
  return (
    <label className="parameter-control">
      <span>{label}<code>{format(value)}</code></span>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(event) => onChange(Number(event.target.value))} />
    </label>
  );
}

function PromptView() {
  const prompt = useVisualizerStore((state) => state.prompt);
  const setPrompt = useVisualizerStore((state) => state.setPrompt);
  const setView = useVisualizerStore((state) => state.setView);
  const setRunStatus = useVisualizerStore((state) => state.setRunStatus);
  const timer = useRef<number | null>(null);

  useEffect(() => () => { if (timer.current) window.clearTimeout(timer.current); }, []);
  const generate = () => {
    if (!prompt.trim()) return;
    setRunStatus("running");
    setView("trace");
    timer.current = window.setTimeout(() => setRunStatus("complete"), 1400);
  };

  return (
    <main className="prompt-view">
      <header className="landing-header">
        <Brand />
        <div className="landing-actions"><button type="button"><Info size={14} /> Method notes</button><div className="mode-pill"><span /> Mock trace</div></div>
      </header>
      <section className="hero-workspace">
        <div className="eyebrow">Qwen2.5-0.5B-Instruct · decoder-only transformer</div>
        <h1>See the computation<br />behind the completion.</h1>
        <p className="hero-copy">Follow a prompt from characters to tokens, through every transformer layer, and into the probability that selects the next token.</p>
        <form className="prompt-card" onSubmit={(event) => { event.preventDefault(); generate(); }}>
          <label htmlFor="prompt">Ask the model anything</label>
          <div className="prompt-row">
            <input id="prompt" value={prompt} onChange={(event) => setPrompt(event.target.value)} aria-label="Prompt" />
            <button type="submit"><Play size={15} fill="currentColor" /> Generate trace</button>
          </div>
          <div className="prompt-meta">
            <button type="button">Qwen2.5-0.5B <ChevronDown size={13} /></button>
            <span>Temp 0.70</span><span>Top-K 40</span><span>Top-P 0.90</span><span>8 new tokens</span>
          </div>
        </form>
        <p className="fixture-disclosure"><i /> Interactive fixture mode uses deterministic educational values. Real mode only displays captured or explicitly derived model data.</p>
      </section>
      <section className="landing-path" aria-label="Inference stages">
        {[
          ["01", "Human input", "Raw text → words"], ["02", "Model input", "Tokens → embeddings"], ["03", "24 layers", "Attention + SwiGLU"], ["04", "Prediction", "Logits → sampling"], ["05", "Generation", "Selected output token"],
        ].map(([number, title, detail], index) => <div key={number}><small>{number}</small><strong>{title}</strong><span>{detail}</span>{index < 4 && <b>→</b>}</div>)}
      </section>
    </main>
  );
}

function RunControls() {
  const prompt = useVisualizerStore((state) => state.prompt);
  const setPrompt = useVisualizerStore((state) => state.setPrompt);
  const runStatus = useVisualizerStore((state) => state.runStatus);
  const setRunStatus = useVisualizerStore((state) => state.setRunStatus);
  const temperature = useVisualizerStore((state) => state.temperature);
  const setTemperature = useVisualizerStore((state) => state.setTemperature);
  const topK = useVisualizerStore((state) => state.topK);
  const setTopK = useVisualizerStore((state) => state.setTopK);
  const topP = useVisualizerStore((state) => state.topP);
  const setTopP = useVisualizerStore((state) => state.setTopP);
  const maxNewTokens = useVisualizerStore((state) => state.maxNewTokens);
  const setMaxNewTokens = useVisualizerStore((state) => state.setMaxNewTokens);

  return (
    <aside className="run-controls">
      <div className="control-section">
        <span className="control-label">Run configuration</span>
        <button className="model-select" type="button"><span><small>Model</small><strong>Qwen2.5-0.5B</strong></span><ChevronDown size={14} /></button>
        <label className="prompt-field"><span>Prompt</span><textarea value={prompt} onChange={(event) => setPrompt(event.target.value)} rows={4} /></label>
      </div>
      <div className="control-section parameters">
        <span className="control-label">Sampling</span>
        <Parameter label="Temperature" value={temperature} min={0.1} max={2} step={0.05} onChange={setTemperature} format={(value) => value.toFixed(2)} />
        <Parameter label="Top-K" value={topK} min={1} max={100} step={1} onChange={setTopK} />
        <Parameter label="Top-P" value={topP} min={0.1} max={1} step={0.01} onChange={setTopP} format={(value) => value.toFixed(2)} />
        <Parameter label="New tokens" value={maxNewTokens} min={1} max={32} step={1} onChange={setMaxNewTokens} />
        <p>Sampling controls replay captured fixture logits without recomputing layers.</p>
      </div>
      <div className="control-section run-actions">
        <button type="button" className="primary-control" onClick={() => setRunStatus(runStatus === "paused" ? "running" : "paused")}>
          {runStatus === "paused" ? <Play size={14} /> : <Pause size={14} />} {runStatus === "paused" ? "Resume" : "Pause"}
        </button>
        <button type="button" aria-label="Generate next token"><StepForward size={15} /></button>
        <button type="button" aria-label="Stop generation"><CircleStop size={15} /></button>
      </div>
      <div className="control-footer"><i className={runStatus === "running" ? "is-running" : ""} /><span>{runStatus === "running" ? "Tracing layer 18 / 24" : "Trace complete"}</span><code>mock</code></div>
    </aside>
  );
}

function GenerationTimeline() {
  const selectedToken = useVisualizerStore((state) => state.selectedToken);
  const setSelectedToken = useVisualizerStore((state) => state.setSelectedToken);
  return (
    <footer className="generation-timeline">
      <div className="timeline-label"><span>Generation</span><small>select a step to inspect its trace</small></div>
      <div className="timeline-prompt">The capital of Germany is</div>
      <div className="timeline-arrow">→</div>
      <div className="timeline-steps">
        {MOCK_GENERATION.map((step) => <button type="button" className={selectedToken === step.index ? "is-active" : ""} onClick={() => setSelectedToken(step.index)} key={step.index}><small>{step.index}</small><strong>{step.token}</strong></button>)}
      </div>
      <button className="timeline-reset" type="button" aria-label="Reset playback"><RotateCcw size={14} /></button>
    </footer>
  );
}

function TraceView() {
  const inspectorOpen = useVisualizerStore((state) => state.inspectorOpen);
  const selectedNodeId = useVisualizerStore((state) => state.selectedNodeId);
  return (
    <main className={`trace-view ${inspectorOpen ? "has-inspector" : ""}`}>
      <header className="trace-header">
        <Brand compact />
        <div className="trace-title"><span>Run</span><strong>The capital of Germany is</strong><code>qwen · mock-7f31</code></div>
        <div className="header-actions"><div className="mode-pill"><span /> Mock trace</div><button type="button" aria-label="Collapse controls"><PanelLeftClose size={16} /></button></div>
      </header>
      <RunControls />
      <section className="trace-stage">
        <ModelNavigation />
        <InferenceCanvas />
        <GenerationTimeline />
      </section>
      {inspectorOpen && <InspectorPanel key={selectedNodeId ?? "none"} />}
    </main>
  );
}

export function VisualizerApp() {
  const view = useVisualizerStore((state) => state.view);
  return view === "prompt" ? <PromptView /> : <TraceView />;
}
