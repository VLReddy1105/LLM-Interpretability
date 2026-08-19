import { describe, expect, it } from "vitest";
import { calculateSampling } from "./sampling";

const candidates = [
  { token: "A", logit: 4 },
  { token: "B", logit: 2 },
  { token: "C", logit: 1 },
];

describe("calculateSampling", () => {
  it("renormalizes eligible candidates", () => {
    const result = calculateSampling(candidates, 0.7, 3, 0.9);
    expect(result.filter((item) => item.eligible).reduce((sum, item) => sum + item.probability, 0)).toBeCloseTo(1);
  });

  it("flattens the distribution as temperature increases", () => {
    const cold = calculateSampling(candidates, 0.2, 3, 1);
    const warm = calculateSampling(candidates, 2, 3, 1);
    expect(cold[0].probability).toBeGreaterThan(warm[0].probability);
  });
});
