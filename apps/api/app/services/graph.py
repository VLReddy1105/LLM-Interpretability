from __future__ import annotations

from app.schemas.trace import GraphEdge, GraphNode, GraphTrace, ModelMetadata


def serialize_overview_graph(model: ModelMetadata) -> GraphTrace:
    nodes = [
        GraphNode(id="input", kind="input", label="Raw prompt", expandable=True),
        GraphNode(id="words", kind="words", label="Human-readable words", expandable=True),
        GraphNode(id="tokens", kind="tokens", label="Tokenizer output", expandable=True),
        GraphNode(id="embeddings", kind="tensor", label="Token embeddings", expandable=True),
    ]
    nodes.extend(
        GraphNode(
            id=f"layer-{layer}",
            kind="layer",
            label=f"Transformer layer {layer}",
            layer=layer,
            expandable=True,
            metadata={"hidden_size": model.hidden_size},
        )
        for layer in range(model.layers)
    )
    nodes.extend([
        GraphNode(id="final-norm", kind="norm", label="Final RMSNorm", expandable=True),
        GraphNode(id="lm-head", kind="projection", label="LM head", expandable=True),
        GraphNode(id="logits", kind="tensor", label="Raw logits", expandable=True),
        GraphNode(id="sampling", kind="sampling", label="Temperature · Top-K · Top-P", expandable=True),
        GraphNode(id="output", kind="output", label="Generated token", expandable=True),
    ])
    edges: list[GraphEdge] = []
    for source, target in zip(nodes, nodes[1:]):
        relation = "sampling" if source.id in {"logits", "sampling"} else "data-flow"
        edges.append(GraphEdge(id=f"{source.id}-{target.id}", source=source.id, target=target.id, relation=relation))
    return GraphTrace(nodes=nodes, edges=edges)
