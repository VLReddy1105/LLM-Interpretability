import { create } from "zustand";

interface VisualizerState {
  view: "prompt" | "trace";
  runStatus: "idle" | "running" | "paused" | "complete";
  selectedNodeId: string | null;
  expandedLayer: number | null;
  selectedLayer: number;
  selectedHead: number;
  selectedToken: number;
  hoveredMatrixCell: [number, number] | null;
  inspectorOpen: boolean;
  temperature: number;
  topK: number;
  topP: number;
  maxNewTokens: number;
  prompt: string;
  setView: (view: VisualizerState["view"]) => void;
  setRunStatus: (status: VisualizerState["runStatus"]) => void;
  selectNode: (id: string | null) => void;
  setExpandedLayer: (layer: number | null) => void;
  setSelectedLayer: (layer: number) => void;
  setSelectedHead: (head: number) => void;
  setSelectedToken: (token: number) => void;
  setHoveredMatrixCell: (cell: [number, number] | null) => void;
  closeInspector: () => void;
  setTemperature: (value: number) => void;
  setTopK: (value: number) => void;
  setTopP: (value: number) => void;
  setMaxNewTokens: (value: number) => void;
  setPrompt: (value: string) => void;
}

export const useVisualizerStore = create<VisualizerState>((set) => ({
  view: "prompt",
  runStatus: "idle",
  selectedNodeId: null,
  expandedLayer: null,
  selectedLayer: 14,
  selectedHead: 7,
  selectedToken: 4,
  hoveredMatrixCell: null,
  inspectorOpen: false,
  temperature: 0.7,
  topK: 40,
  topP: 0.9,
  maxNewTokens: 8,
  prompt: "The capital of Germany is",
  setView: (view) => set({ view }),
  setRunStatus: (runStatus) => set({ runStatus }),
  selectNode: (selectedNodeId) => set({ selectedNodeId, inspectorOpen: selectedNodeId !== null }),
  setExpandedLayer: (expandedLayer) => set({ expandedLayer, selectedLayer: expandedLayer ?? 14 }),
  setSelectedLayer: (selectedLayer) => set({ selectedLayer }),
  setSelectedHead: (selectedHead) => set({ selectedHead }),
  setSelectedToken: (selectedToken) => set({ selectedToken }),
  setHoveredMatrixCell: (hoveredMatrixCell) => set({ hoveredMatrixCell }),
  closeInspector: () => set({ inspectorOpen: false, selectedNodeId: null }),
  setTemperature: (temperature) => set({ temperature }),
  setTopK: (topK) => set({ topK }),
  setTopP: (topP) => set({ topP }),
  setMaxNewTokens: (maxNewTokens) => set({ maxNewTokens }),
  setPrompt: (prompt) => set({ prompt }),
}));
