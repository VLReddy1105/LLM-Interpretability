import { BaseEdge, EdgeLabelRenderer, getBezierPath, type EdgeProps } from "@xyflow/react";
import type { TraceFlowEdge } from "./graph-data";

export function SemanticEdge({ sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition, data, markerEnd }: EdgeProps<TraceFlowEdge>) {
  const [path, labelX, labelY] = getBezierPath({ sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition, curvature: 0.35 });
  const relation = data?.relation ?? "data-flow";
  const style = relation === "residual"
    ? { stroke: "#4f7669", strokeWidth: 2.2, strokeDasharray: "6 4" }
    : relation === "sampling"
      ? { stroke: "#a67224", strokeWidth: 2 }
      : relation === "multiplication"
        ? { stroke: "#6a78a7", strokeWidth: 1.65 }
        : { stroke: "#a6b0ab", strokeWidth: 1.45 };

  return (
    <>
      <BaseEdge path={path} markerEnd={markerEnd} style={style} />
      {data?.label && (
        <EdgeLabelRenderer>
          <span className="edge-label" style={{ transform: `translate(-50%, -50%) translate(${labelX}px, ${labelY}px)` }}>{data.label}</span>
        </EdgeLabelRenderer>
      )}
    </>
  );
}
