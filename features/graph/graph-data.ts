import type { Edge, Node } from "@xyflow/react";
import type { TraceNodeData } from "@/features/visualizer/types";

export interface SemanticEdgeData extends Record<string, unknown> {
  relation: "data-flow" | "residual" | "projection" | "multiplication" | "sampling";
  label?: string;
  magnitude?: number;
}

export type TraceFlowNode = Node<TraceNodeData, "trace">;
export type TraceFlowEdge = Edge<SemanticEdgeData, "semantic">;

const tensor = (shape: number[], provenance: "fixture" | "derived" = "fixture") => ({
  shape,
  dtype: "float32",
  min: -2.84,
  max: 3.17,
  mean: 0.014,
  norm: 27.61,
  provenance,
});

function node(id: string, data: TraceNodeData): TraceFlowNode {
  return { id, type: "trace", position: { x: 0, y: 0 }, data };
}

function edge(
  source: string,
  target: string,
  relation: SemanticEdgeData["relation"] = "data-flow",
  label?: string,
): TraceFlowEdge {
  return {
    id: `${source}-${target}-${relation}`,
    source,
    target,
    type: "semantic",
    data: { relation, label },
  };
}

function expandedLayer(layer: number, previousId: string) {
  const p = `l${layer}`;
  const nodes: TraceFlowNode[] = [
    node(`${p}-pre-norm`, { label: "RMSNorm", eyebrow: `Layer ${layer} · attention`, detail: "Pre-normalization", metric: "[tokens, 896]", kind: "norm", layer, accent: "green", provenance: "fixture", tensor: tensor([5, 896]) }),
    node(`${p}-q`, { label: "Q projection", eyebrow: "Linear", detail: "14 query heads", metric: "[5, 14, 64]", kind: "projection", layer, accent: "blue", provenance: "fixture", tensor: tensor([5, 14, 64]) }),
    node(`${p}-k`, { label: "K projection", eyebrow: "Linear", detail: "2 key heads · GQA", metric: "[5, 2, 64]", kind: "projection", layer, accent: "blue", provenance: "fixture", tensor: tensor([5, 2, 64]) }),
    node(`${p}-v`, { label: "V projection", eyebrow: "Linear", detail: "2 value heads · GQA", metric: "[5, 2, 64]", kind: "projection", layer, accent: "blue", provenance: "fixture", tensor: tensor([5, 2, 64]) }),
    node(`${p}-q-rope`, { label: "RoPE (Q)", eyebrow: "Position", detail: "Rotary transform", kind: "rope", layer, accent: "violet", provenance: "derived" }),
    node(`${p}-k-rope`, { label: "RoPE (K)", eyebrow: "Position", detail: "Rotary transform", kind: "rope", layer, accent: "violet", provenance: "derived" }),
    node(`${p}-scores`, { label: "Q × Kᵀ", eyebrow: "Attention scores", detail: "Scale by √64", metric: "[14, 5, 5]", kind: "matrix", layer, accent: "amber", provenance: "derived", tensor: tensor([14, 5, 5], "derived") }),
    node(`${p}-mask`, { label: "Causal mask", eyebrow: "Constraint", detail: "Future positions → −∞", metric: "lower triangular", kind: "matrix", layer, accent: "neutral", provenance: "derived" }),
    node(`${p}-softmax`, { label: "Softmax", eyebrow: "Attention probabilities", detail: "Rows sum to 1.0", metric: "head 7 selected", kind: "matrix", layer, accent: "amber", provenance: "derived", tensor: tensor([14, 5, 5], "derived") }),
    node(`${p}-weighted`, { label: "Attention × V", eyebrow: "Weighted values", detail: "Combine attended values", metric: "[5, 14, 64]", kind: "operation", layer, accent: "blue", provenance: "derived", tensor: tensor([5, 14, 64], "derived") }),
    node(`${p}-o-proj`, { label: "Output projection", eyebrow: "o_proj", detail: "Heads → residual width", metric: "[5, 896]", kind: "projection", layer, accent: "blue", provenance: "fixture", tensor: tensor([5, 896]) }),
    node(`${p}-attn-add`, { label: "+", eyebrow: "Residual addition", detail: "x + Δattention", metric: "Δ norm 4.81", kind: "residual", layer, accent: "green", provenance: "derived", tensor: tensor([5, 896], "derived") }),
    node(`${p}-post-norm`, { label: "RMSNorm", eyebrow: `Layer ${layer} · MLP`, detail: "Post-attention norm", metric: "[5, 896]", kind: "norm", layer, accent: "green", provenance: "fixture", tensor: tensor([5, 896]) }),
    node(`${p}-gate`, { label: "Gate projection", eyebrow: "gate_proj", detail: "896 → 4,864", metric: "[5, 4864]", kind: "projection", layer, accent: "violet", provenance: "fixture", tensor: tensor([5, 4864]) }),
    node(`${p}-up`, { label: "Up projection", eyebrow: "up_proj", detail: "896 → 4,864", metric: "[5, 4864]", kind: "projection", layer, accent: "violet", provenance: "fixture", tensor: tensor([5, 4864]) }),
    node(`${p}-silu`, { label: "SiLU", eyebrow: "Activation", detail: "silu(gate)", metric: "top 24 features", kind: "operation", layer, accent: "violet", provenance: "derived" }),
    node(`${p}-multiply`, { label: "×", eyebrow: "SwiGLU gate", detail: "silu(gate) × up", metric: "elementwise", kind: "operation", layer, accent: "violet", provenance: "derived", tensor: tensor([5, 4864], "derived") }),
    node(`${p}-down`, { label: "Down projection", eyebrow: "down_proj", detail: "4,864 → 896", metric: "[5, 896]", kind: "projection", layer, accent: "violet", provenance: "fixture", tensor: tensor([5, 896]) }),
    node(`${p}-mlp-add`, { label: "+", eyebrow: "Residual addition", detail: "x′ + ΔMLP", metric: "output xₗ₊₁", kind: "residual", layer, accent: "green", provenance: "derived", tensor: tensor([5, 896], "derived") }),
  ];
  const edges: TraceFlowEdge[] = [
    edge(previousId, `${p}-pre-norm`),
    edge(`${p}-pre-norm`, `${p}-q`, "projection"),
    edge(`${p}-pre-norm`, `${p}-k`, "projection"),
    edge(`${p}-pre-norm`, `${p}-v`, "projection"),
    edge(`${p}-q`, `${p}-q-rope`),
    edge(`${p}-k`, `${p}-k-rope`),
    edge(`${p}-q-rope`, `${p}-scores`, "multiplication"),
    edge(`${p}-k-rope`, `${p}-scores`, "multiplication"),
    edge(`${p}-scores`, `${p}-mask`),
    edge(`${p}-mask`, `${p}-softmax`),
    edge(`${p}-softmax`, `${p}-weighted`, "multiplication"),
    edge(`${p}-v`, `${p}-weighted`, "multiplication"),
    edge(`${p}-weighted`, `${p}-o-proj`, "projection"),
    edge(`${p}-o-proj`, `${p}-attn-add`),
    edge(previousId, `${p}-attn-add`, "residual", "residual stream"),
    edge(`${p}-attn-add`, `${p}-post-norm`),
    edge(`${p}-post-norm`, `${p}-gate`, "projection"),
    edge(`${p}-post-norm`, `${p}-up`, "projection"),
    edge(`${p}-gate`, `${p}-silu`),
    edge(`${p}-silu`, `${p}-multiply`, "multiplication"),
    edge(`${p}-up`, `${p}-multiply`, "multiplication"),
    edge(`${p}-multiply`, `${p}-down`, "projection"),
    edge(`${p}-down`, `${p}-mlp-add`),
    edge(`${p}-attn-add`, `${p}-mlp-add`, "residual", "residual stream"),
  ];
  return { nodes, edges };
}

export function buildGraph(expandedLayerNumber: number | null) {
  const nodes: TraceFlowNode[] = [
    node("input", { label: "The capital of Germany is", eyebrow: "Raw prompt", detail: "25 characters · English", kind: "input", accent: "neutral", provenance: "fixture" }),
    node("words", { label: "5 words", eyebrow: "Human-readable split", detail: "The · capital · of · Germany · is", kind: "words", accent: "neutral", provenance: "fixture" }),
    node("tokens", { label: "5 tokens", eyebrow: "Qwen tokenizer", detail: "Token IDs + positions", metric: "1:1 in this fixture", kind: "tokens", accent: "green", provenance: "fixture" }),
    node("embeddings", { label: "Token embeddings", eyebrow: "embed_tokens", detail: "No additive position matrix", metric: "[5, 896]", kind: "tensor", accent: "blue", provenance: "fixture", tensor: tensor([5, 896]) }),
  ];
  const edges: TraceFlowEdge[] = [edge("input", "words"), edge("words", "tokens"), edge("tokens", "embeddings")];

  let previousId = "embeddings";
  for (let layer = 0; layer < 24; layer += 1) {
    if (expandedLayerNumber === layer) {
      const expanded = expandedLayer(layer, previousId);
      nodes.push(...expanded.nodes);
      edges.push(...expanded.edges);
    } else {
      const id = `layer-${layer}`;
      nodes.push(node(id, {
        label: `Transformer layer ${layer}`,
        eyebrow: `L${String(layer).padStart(2, "0")}`,
        detail: "RMSNorm · GQA · SwiGLU",
        metric: "[5, 896]",
        kind: "layer",
        layer,
        expandable: true,
        accent: layer === 14 ? "green" : "neutral",
        provenance: "fixture",
        tensor: tensor([5, 896]),
      }));
      edges.push(edge(previousId, id));
      previousId = id;
    }
    if (expandedLayerNumber === layer) previousId = `${pFor(layer)}-mlp-add`;
  }

  nodes.push(
    node("final-norm", { label: "Final RMSNorm", eyebrow: "model.norm", detail: "Normalize final hidden state", metric: "[5, 896]", kind: "norm", accent: "green", provenance: "fixture", tensor: tensor([5, 896]) }),
    node("lm-head", { label: "LM head", eyebrow: "Vocabulary projection", detail: "Hidden → vocabulary", metric: "[5, 151936]", kind: "projection", accent: "blue", provenance: "fixture", tensor: tensor([5, 151936]) }),
    node("logits", { label: "Raw logits", eyebrow: "Next-token scores", detail: "151,936 candidates", metric: "Berlin 13.721", kind: "tensor", accent: "amber", provenance: "fixture", tensor: tensor([151936]) }),
    node("sampling", { label: "Sampling", eyebrow: "Temperature · K · P", detail: "Filter then renormalize", metric: "P(Berlin) 0.91", kind: "sampling", accent: "amber", provenance: "derived" }),
    node("output", { label: "Berlin", eyebrow: "Generated token", detail: "Selected at step 0", metric: "token ID 6543", kind: "output", accent: "green", provenance: "fixture" }),
  );
  edges.push(edge(previousId, "final-norm"));
  edges.push(edge("final-norm", "lm-head", "projection"), edge("lm-head", "logits", "projection"), edge("logits", "sampling", "sampling"), edge("sampling", "output", "sampling"));
  return { nodes, edges };
}

function pFor(layer: number) {
  return `l${layer}`;
}
