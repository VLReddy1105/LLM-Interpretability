import ELK from "elkjs/lib/elk.bundled.js";
import type { TraceFlowEdge, TraceFlowNode } from "./graph-data";

const elk = new ELK();

function dimensions(node: TraceFlowNode) {
  if (node.data.kind === "input") return { width: 250, height: 104 };
  if (node.data.kind === "words") return { width: 225, height: 118 };
  if (node.data.kind === "tokens") return { width: 230, height: 152 };
  if (node.data.kind === "residual") return { width: 108, height: 92 };
  return { width: 176, height: 104 };
}

export async function layoutGraph(nodes: TraceFlowNode[], edges: TraceFlowEdge[]) {
  const graph = await elk.layout({
    id: "trace-root",
    layoutOptions: {
      "elk.algorithm": "layered",
      "elk.direction": "RIGHT",
      "elk.spacing.nodeNode": "46",
      "elk.layered.spacing.nodeNodeBetweenLayers": "76",
      "elk.layered.nodePlacement.strategy": "NETWORK_SIMPLEX",
      "elk.layered.crossingMinimization.strategy": "LAYER_SWEEP",
      "elk.edgeRouting": "SPLINES",
      "elk.padding": "[top=48,left=48,bottom=48,right=48]",
    },
    children: nodes.map((item) => ({ id: item.id, ...dimensions(item) })),
    edges: edges.map((item) => ({ id: item.id, sources: [item.source], targets: [item.target] })),
  });

  const positions = new Map(graph.children?.map((child) => [child.id, child]) ?? []);
  return {
    nodes: nodes.map((item) => {
      const position = positions.get(item.id);
      const size = dimensions(item);
      return {
        ...item,
        position: { x: position?.x ?? 0, y: position?.y ?? 0 },
        style: { width: size.width, height: size.height },
      };
    }),
    edges,
  };
}
