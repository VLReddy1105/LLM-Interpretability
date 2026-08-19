import { MOCK_CANDIDATES } from "@/features/visualizer/mock-trace";
import { useVisualizerStore } from "@/stores/use-visualizer-store";
import { calculateSampling } from "./sampling";

export function ProbabilityList() {
  const temperature = useVisualizerStore((state) => state.temperature);
  const topK = useVisualizerStore((state) => state.topK);
  const topP = useVisualizerStore((state) => state.topP);
  const candidates = calculateSampling(MOCK_CANDIDATES, temperature, topK, topP);

  return (
    <div className="probability-list">
      <div className="probability-head"><span>Candidate</span><span>Probability</span></div>
      {candidates.map((candidate) => (
        <div className={`candidate-row ${candidate.eligible ? "" : "is-excluded"}`} key={candidate.token}>
          <span className="candidate-rank">{candidate.rank}</span>
          <strong>{candidate.token.replace(/^ /, "Ġ")}</strong>
          <span className="probability-bar"><i style={{ width: `${Math.max(2, candidate.probability * 100)}%` }} /></span>
          <code>{candidate.eligible ? `${(candidate.probability * 100).toFixed(2)}%` : "excluded"}</code>
          {candidate.eligible && candidate.cumulativeProbability >= topP && <em>nucleus edge</em>}
        </div>
      ))}
      <p className="data-note">Derived from deterministic fixture logits. Changing sampling controls does not rerun transformer layers.</p>
    </div>
  );
}
