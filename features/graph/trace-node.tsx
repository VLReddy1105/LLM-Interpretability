import { Handle, Position, type NodeProps } from "@xyflow/react";
import { Braces, ChevronRight, CircleDot, Grid3X3, Network, Sparkles } from "lucide-react";
import { MOCK_TOKENS, MOCK_WORDS } from "@/features/visualizer/mock-trace";
import { useVisualizerStore } from "@/stores/use-visualizer-store";
import type { TraceFlowNode } from "./graph-data";

const kindIcon = {
  input: Braces,
  words: Braces,
  tokens: CircleDot,
  tensor: Grid3X3,
  layer: Network,
  norm: CircleDot,
  projection: Network,
  rope: Network,
  matrix: Grid3X3,
  operation: CircleDot,
  residual: CircleDot,
  sampling: Sparkles,
  output: Sparkles,
};

export function TraceNode({ data, selected }: NodeProps<TraceFlowNode>) {
  const Icon = kindIcon[data.kind];
  const setExpandedLayer = useVisualizerStore((state) => state.setExpandedLayer);
  const provenance = data.provenance === "fixture" ? "mock" : data.provenance;

  return (
    <article className={`trace-node trace-node--${data.accent ?? "neutral"} ${selected ? "is-selected" : ""}`}>
      <Handle type="target" position={Position.Left} className="trace-handle" />
      <div className="node-eyebrow"><Icon size={12} strokeWidth={1.8} /><span>{data.eyebrow}</span></div>
      <strong className="node-title">{data.label}</strong>

      {data.kind === "words" && (
        <div className="node-chips">{MOCK_WORDS.map((word) => <span key={word}>{word}</span>)}</div>
      )}
      {data.kind === "tokens" && (
        <div className="node-token-list">
          {MOCK_TOKENS.map((token) => <span key={token.id}><b>{token.text}</b><small>{token.id}</small></span>)}
        </div>
      )}

      {data.kind !== "words" && data.kind !== "tokens" && data.detail && <p>{data.detail}</p>}
      {data.metric && <code>{data.metric}</code>}

      <footer>
        <span className={`provenance provenance--${provenance}`}>{provenance ?? "metadata"}</span>
        {data.expandable && data.layer !== undefined && (
          <button
            type="button"
            className="nodrag"
            onClick={(event) => {
              event.stopPropagation();
              setExpandedLayer(data.layer ?? null);
            }}
            aria-label={`Expand layer ${data.layer}`}
          >
            Inspect <ChevronRight size={12} />
          </button>
        )}
      </footer>
      <Handle type="source" position={Position.Right} className="trace-handle" />
    </article>
  );
}
