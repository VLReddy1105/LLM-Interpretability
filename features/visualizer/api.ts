import { useMutation, useQuery } from "@tanstack/react-query";

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export interface ApiRun {
  run_id: string;
  status: "queued" | "running" | "complete" | "error";
  mode: "real" | "mock";
  prompt: string;
  output: string;
}

export function useRun(runId: string | null) {
  return useQuery({
    queryKey: ["run", runId],
    enabled: Boolean(runId),
    queryFn: async () => {
      const response = await fetch(`${API_URL}/api/runs/${runId}`);
      if (!response.ok) throw new Error("Unable to load trace run");
      return response.json() as Promise<ApiRun>;
    },
    refetchInterval: (query) => query.state.data?.status === "running" ? 750 : false,
  });
}

export function useCreateRun() {
  return useMutation({
    mutationFn: async (payload: { prompt: string; mode: "real" | "mock" }) => {
      const response = await fetch(`${API_URL}/api/runs`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!response.ok) throw new Error("Unable to create trace run");
      return response.json() as Promise<ApiRun>;
    },
  });
}
