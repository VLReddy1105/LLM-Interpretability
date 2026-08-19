import type { CandidateToken, SamplingCandidate } from "@/features/visualizer/types";

export function calculateSampling(candidates: CandidateToken[], temperature: number, topK: number, topP: number): SamplingCandidate[] {
  const safeTemperature = Math.max(temperature, 0.01);
  const ordered = [...candidates].sort((a, b) => b.logit - a.logit).slice(0, Math.max(1, topK));
  const maxScaled = Math.max(...ordered.map((candidate) => candidate.logit / safeTemperature));
  const exponentials = ordered.map((candidate) => Math.exp(candidate.logit / safeTemperature - maxScaled));
  const denominator = exponentials.reduce((sum, value) => sum + value, 0);
  const rawProbabilities = exponentials.map((value) => value / denominator);

  let cumulative = 0;
  const withEligibility = ordered.map((candidate, index) => {
    cumulative += rawProbabilities[index];
    const previousCumulative = cumulative - rawProbabilities[index];
    return { candidate, rawProbability: rawProbabilities[index], cumulative, eligible: index === 0 || previousCumulative < topP };
  });
  const eligibleMass = withEligibility.reduce((sum, item) => sum + (item.eligible ? item.rawProbability : 0), 0);

  return withEligibility.map((item, index) => ({
    ...item.candidate,
    rank: index + 1,
    probability: item.eligible ? item.rawProbability / eligibleMass : 0,
    cumulativeProbability: item.cumulative,
    eligible: item.eligible,
  }));
}
