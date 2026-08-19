import type { CandidateToken, GenerationStep, ModelMetadata, TokenTrace } from "./types";

export const MOCK_MODEL: ModelMetadata = {
  id: "Qwen/Qwen2.5-0.5B-Instruct",
  displayName: "Qwen2.5-0.5B-Instruct",
  architecture: "Qwen2ForCausalLM",
  layers: 24,
  hiddenSize: 896,
  attentionHeads: 14,
  kvHeads: 2,
  headDimension: 64,
  intermediateSize: 4864,
  vocabularySize: 151936,
};

export const MOCK_WORDS = ["The", "capital", "of", "Germany", "is"];

// Deterministic fixture values. Real mode never imports this module.
export const MOCK_TOKENS: TokenTrace[] = [
  { text: "The", decoded: "The", id: 785, position: 0, wordIndex: 0, special: false },
  { text: "Ġcapital", decoded: " capital", id: 6722, position: 1, wordIndex: 1, special: false },
  { text: "Ġof", decoded: " of", id: 315, position: 2, wordIndex: 2, special: false },
  { text: "ĠGermany", decoded: " Germany", id: 5543, position: 3, wordIndex: 3, special: false },
  { text: "Ġis", decoded: " is", id: 374, position: 4, wordIndex: 4, special: false },
];

export const MOCK_CANDIDATES: CandidateToken[] = [
  { token: " Berlin", logit: 13.721 },
  { token: " Munich", logit: 11.109 },
  { token: " Germany", logit: 10.821 },
  { token: " Frankfurt", logit: 9.634 },
  { token: " located", logit: 8.912 },
  { token: " Bonn", logit: 8.408 },
  { token: ".", logit: 7.992 },
  { token: " the", logit: 7.615 },
];

export const MOCK_GENERATION: GenerationStep[] = [
  { index: 0, token: "Berlin", tokenId: 6543, status: "active" },
  { index: 1, token: ".", tokenId: 13, status: "complete" },
  { index: 2, token: "It", tokenId: 2132, status: "complete" },
  { index: 3, token: "is", tokenId: 374, status: "complete" },
  { index: 4, token: "the", tokenId: 279, status: "complete" },
];

export const MOCK_ATTENTION = [
  [1.0, 0, 0, 0, 0],
  [0.31, 0.69, 0, 0, 0],
  [0.18, 0.37, 0.45, 0, 0],
  [0.09, 0.58, 0.11, 0.22, 0],
  [0.06, 0.17, 0.08, 0.61, 0.08],
];

export const MOCK_Q_SLICE = [
  [0.281, -0.145, 0.012, 0.882, -0.234, 0.118],
  [-0.091, 0.721, 0.142, -0.193, 0.441, 0.052],
  [0.114, 0.031, -0.451, 0.212, 0.076, -0.319],
  [0.819, -0.227, 0.521, 0.172, -0.094, 0.337],
  [-0.142, 0.317, 0.092, 0.447, 0.201, -0.113],
];
