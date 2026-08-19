export type TraceNodeKind =
  | "input"
  | "words"
  | "tokens"
  | "tensor"
  | "layer"
  | "norm"
  | "projection"
  | "rope"
  | "matrix"
  | "operation"
  | "residual"
  | "sampling"
  | "output";

export type DataProvenance = "captured" | "derived" | "summary" | "fixture";

export interface TensorSummary {
  shape: number[];
  dtype: string;
  min: number;
  max: number;
  mean: number;
  norm: number;
  provenance: DataProvenance;
}

export interface TraceNodeData extends Record<string, unknown> {
  label: string;
  eyebrow: string;
  detail?: string;
  metric?: string;
  kind: TraceNodeKind;
  layer?: number;
  expandable?: boolean;
  provenance?: DataProvenance;
  tensor?: TensorSummary;
  accent?: "green" | "blue" | "amber" | "violet" | "neutral";
}

export interface TokenTrace {
  text: string;
  decoded: string;
  id: number;
  position: number;
  wordIndex: number;
  special: boolean;
}

export interface ModelMetadata {
  id: string;
  displayName: string;
  architecture: string;
  layers: number;
  hiddenSize: number;
  attentionHeads: number;
  kvHeads: number;
  headDimension: number;
  intermediateSize: number;
  vocabularySize: number;
}

export interface CandidateToken {
  token: string;
  logit: number;
}

export interface SamplingCandidate extends CandidateToken {
  probability: number;
  cumulativeProbability: number;
  eligible: boolean;
  rank: number;
}

export interface GenerationStep {
  index: number;
  token: string;
  tokenId: number;
  status: "complete" | "active" | "pending";
}
