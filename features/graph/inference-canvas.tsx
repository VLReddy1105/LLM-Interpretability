"use client";

import { useCallback, useEffect, useMemo } from "react";
import {
  Background,
  BackgroundVariant,
  MarkerType,
  MiniMap,
  Panel,
  ReactFlow,
  ReactFlowProvider,
  useEdgesState,
  useNodesState,
  useReactFlow,
} from "@xyflow/react";
import { Focus, Layers2, Maximize2, Minus, Plus } from "lucide-react";
import "@xyflow/react/dist/style.css";
import { useVisualizerStore } from "@/stores/use-visualizer-store";
import { buildGraph, type TraceFlowEdge, type TraceFlowNode } from "./graph-data";
import { layoutGraph } from "./layout";
import { SemanticEdge } from "./semantic-edge";
import { TraceNode } from "./trace-node";

const nodeTypes = { trace: TraceNode };
const edgeTypes = { semantic: SemanticEdge };

function Canvas() {
  const expandedLayer = useVisualizerStore((state) => state.expandedLayer);
  const selectedNodeId = useVisualizerStore((state) => state.selectedNodeId);
  const selectNode = useVisualizerStore((state) => state.selectNode);
  const setExpandedLayer = useVisualizerStore((state) => state.setExpandedLayer);
  const [nodes, setNodes, onNodesChange] = useNodesState<TraceFlowNode>([]);
  const [edges, setEdges, onEdgesChange] = useEdgesState<TraceFlowEdge>([]);
  const { fitView, zoomIn, zoomOut, getNode, setCenter } = useReactFlow<TraceFlowNode, TraceFlowEdge>();
  const rawGraph = useMemo(() => buildGraph(expandedLayer), [expandedLayer]);

  useEffect(() => {
    let current = true;
    layoutGraph(rawGraph.nodes, rawGraph.edges).then((layout) => {
      if (!current) return;
      setNodes(layout.nodes);
      setEdges(layout.edges);
      window.setTimeout(() => fitView({ padding: 0.18, duration: 450 }), 40);
    });
    return () => { current = false; };
  }, [fitView, rawGraph, setEdges, setNodes]);

  const focusSelected = useCallback(() => {
    if (!selectedNodeId) return;
    const selected = getNode(selectedNodeId);
    if (selected) setCenter(selected.position.x + 90, selected.position.y + 52, { zoom: 1.15, duration: 380 });
  }, [getNode, selectedNodeId, setCenter]);

  return (
    <div className="canvas-frame">
      <ReactFlow<TraceFlowNode, TraceFlowEdge>
        nodes={nodes}
        edges={edges}
        nodeTypes={nodeTypes}
        edgeTypes={edgeTypes}
        onNodesChange={onNodesChange}
        onEdgesChange={onEdgesChange}
        onNodeClick={(_, node) => selectNode(node.id)}
        onPaneClick={() => selectNode(null)}
        nodesDraggable={false}
        nodesConnectable={false}
        elementsSelectable
        onlyRenderVisibleElements
        minZoom={0.12}
        maxZoom={1.8}
        fitView
        defaultEdgeOptions={{ markerEnd: { type: MarkerType.ArrowClosed, width: 14, height: 14, color: "#98a39e" } }}
        proOptions={{ hideAttribution: true }}
      >
        <Background variant={BackgroundVariant.Dots} gap={18} size={0.8} color="#d7ddda" />
        <MiniMap
          pannable
          zoomable
          position="bottom-right"
          nodeColor={(node) => node.data.accent === "green" ? "#7d9b8f" : node.data.accent === "amber" ? "#c1a16a" : "#c9cfcc"}
          maskColor="rgba(248, 250, 248, .8)"
          className="trace-minimap"
        />
        <Panel position="top-left" className="canvas-toolbar">
          <button type="button" onClick={() => zoomIn({ duration: 180 })} aria-label="Zoom in"><Plus size={15} /></button>
          <button type="button" onClick={() => zoomOut({ duration: 180 })} aria-label="Zoom out"><Minus size={15} /></button>
          <button type="button" onClick={() => fitView({ padding: 0.18, duration: 350 })} aria-label="Fit graph to view"><Maximize2 size={15} /></button>
          <button type="button" onClick={focusSelected} disabled={!selectedNodeId} aria-label="Focus selected node"><Focus size={15} /></button>
          {expandedLayer !== null && <button type="button" onClick={() => setExpandedLayer(null)} aria-label="Collapse expanded layer"><Layers2 size={15} /></button>}
        </Panel>
        <Panel position="top-right" className="canvas-status"><span className="live-dot" /> Fixture trace · step 0</Panel>
      </ReactFlow>
    </div>
  );
}

export function InferenceCanvas() {
  return <ReactFlowProvider><Canvas /></ReactFlowProvider>;
}
