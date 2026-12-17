import type { Benchmark, Scores } from "./types";

const KEYS = [
  "score",
  "searches",
  "tokens",
  "search_s",
  "task_s",
  "cost",
] as const;

/** Each provider's mean over the benchmarks that every provider has run. */
export function averages(benchmarks: Benchmark[]) {
  const providers = [
    ...new Set(benchmarks.flatMap((b) => b.providers.map((p) => p.provider))),
  ];
  const shared = benchmarks.filter(
    (b) => b.providers.length === providers.length,
  );

  const rows = providers.map((provider) => {
    const found = shared.map(
      (b) => b.providers.find((p) => p.provider === provider) as Scores,
    );
    const mean = (key: (typeof KEYS)[number]) =>
      found.reduce((sum, s) => sum + (s[key] ?? 0), 0) / found.length;
    return {
      provider,
      ...Object.fromEntries(KEYS.map((k) => [k, mean(k)])),
    } as Scores & { cost: number };
  });

  return { rows, shared };
}
