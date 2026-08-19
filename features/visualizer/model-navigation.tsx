import { useVisualizerStore } from "@/stores/use-visualizer-store";

export function ModelNavigation() {
  const expandedLayer = useVisualizerStore((state) => state.expandedLayer);
  const setExpandedLayer = useVisualizerStore((state) => state.setExpandedLayer);
  const selectNode = useVisualizerStore((state) => state.selectNode);
  const stages = ["INPUT", "WORDS", "TOKENS", "EMBED", ...Array.from({ length: 24 }, (_, index) => `L${index}`), "FINAL", "LOGITS", "OUTPUT"];

  const activate = (stage: string) => {
    if (/^L\d+$/.test(stage)) {
      const layer = Number(stage.slice(1));
      setExpandedLayer(layer);
      selectNode(`l${layer}-pre-norm`);
    } else {
      const map: Record<string, string> = { INPUT: "input", WORDS: "words", TOKENS: "tokens", EMBED: "embeddings", FINAL: "final-norm", LOGITS: "logits", OUTPUT: "output" };
      selectNode(map[stage]);
    }
  };

  return (
    <nav className="model-navigation" aria-label="Model execution navigation">
      <span className="navigation-title">Model path</span>
      <div className="navigation-rail">
        {stages.map((stage) => {
          const active = /^L\d+$/.test(stage) && Number(stage.slice(1)) === expandedLayer;
          return <button type="button" className={active ? "is-active" : ""} onClick={() => activate(stage)} key={stage}><i />{stage}</button>;
        })}
      </div>
    </nav>
  );
}
