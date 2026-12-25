import type { Benchmark, Scores } from "./types";

const KEYS = [
  "score",
  "searches",
  "tokens",
  "search_s",
  "task_s",
  "cost",
] as const;

/** Each provider's mean over the benchmarks, leaving out providers that have not run them all. */
export function averages(benchmarks: Benchmark[]) {
  const providers = [
    ...new Set(benchmarks.flatMap((b) => b.providers.map((p) => p.provider))),
  ];
  const ran = (b: Benchmark, provider: string) =>
    b.providers.some((p) => p.provider === provider);
  const complete = providers.filter((p) => benchmarks.every((b) => ran(b, p)));
  const ranked = complete.length ? complete : providers;
  const shared = benchmarks.filter((b) => ranked.every((p) => ran(b, p)));

  const rows = ranked.map((provider) => {
    const found = shared.map(
      (b) => b.providers.find((p) => p.provider === provider) as Scores,
    );
    const mean = (key: (typeof KEYS)[number]) =>
      found.some((s) => s[key] == null)
        ? null
        : found.reduce((sum, s) => sum + (s[key] ?? 0), 0) / found.length;
    return {
      provider,
      ...Object.fromEntries(KEYS.map((k) => [k, mean(k)])),
    } as Scores;
  });
  const missing = providers.filter((p) => !ranked.includes(p));

  return { rows, shared, missing };
}
