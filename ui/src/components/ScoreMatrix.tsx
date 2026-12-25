import { useState } from "react";
import { ArrowDown } from "lucide-react";
import { averages } from "../average";
import { dollars, formatValue } from "../format";
import { MEASURES } from "../measures";
import type { Benchmark } from "../types";
import { ProviderIdentity } from "./ProviderIdentity";

const MEAN = MEASURES[0];

export function ScoreMatrix({
  benchmarks,
  prices,
}: {
  benchmarks: Benchmark[];
  prices: Record<string, number>;
}) {
  const [sortBy, setSortBy] = useState(MEAN.id);

  const { rows, shared } = averages(benchmarks);
  const mean = new Map(
    shared.length === benchmarks.length
      ? rows.map((row) => [row.provider, row.score])
      : [],
  );
  const columns = [
    {
      id: MEAN.id,
      label: MEAN.label,
      detail: `${benchmarks.length} benchmarks`,
    },
    ...benchmarks.map((b) => ({
      id: b.id,
      label: b.label,
      detail: `${b.questions.toLocaleString("en-US")} questions`,
    })),
  ];
  const scores = (id: string) =>
    benchmarks.find((b) => b.id === id)?.providers ?? [];
  const value = (provider: string, column: string) =>
    column === MEAN.id
      ? (mean.get(provider) ?? null)
      : (scores(column).find((p) => p.provider === provider)?.score ?? null);
  const providers = [
    ...new Set(benchmarks.flatMap((b) => b.providers.map((p) => p.provider))),
  ].sort((a, b) => (value(b, sortBy) ?? -1) - (value(a, sortBy) ?? -1));
  const f1 = benchmarks.filter((b) => b.metric === "F1 score");

  return (
    <>
      <div
        className="table-scroll"
        role="region"
        aria-label="Score by provider"
        tabIndex={0}
      >
        <table className="matrix">
          <thead>
            <tr>
              <th scope="col">Provider</th>
              {columns.map((column) => (
                <th
                  scope="col"
                  key={column.id}
                  className={column.id === MEAN.id ? "is-mean" : undefined}
                  aria-sort={column.id === sortBy ? "descending" : undefined}
                >
                  <button type="button" onClick={() => setSortBy(column.id)}>
                    <span className="matrix-name">
                      {column.label}
                      {column.id === sortBy && (
                        <ArrowDown size={12} aria-hidden="true" />
                      )}
                    </span>
                    <small>{column.detail}</small>
                  </button>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {providers.map((id) => (
              <tr key={id} className={id === "desearch" ? "is-desearch" : ""}>
                <th scope="row">
                  <ProviderIdentity
                    id={id}
                    note={
                      prices[id]
                        ? dollars(prices[id] * 1000) + " / 1k searches"
                        : undefined
                    }
                  />
                </th>
                {columns.map((column) => {
                  const score = value(id, column.id);
                  const level = scores(column.id).find(
                    (p) => p.provider === id,
                  )?.level;
                  const classes = [
                    column.id === MEAN.id && "is-mean",
                    level && "is-best",
                  ].filter(Boolean);

                  return (
                    <td key={column.id} className={classes.join(" ")}>
                      {score == null ? (
                        <span className="matrix-empty">Not run</span>
                      ) : (
                        <strong>{formatValue(score, "percent")}</strong>
                      )}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="matrix-note">
        {MEAN.label}: {MEAN.note[0].toLowerCase() + MEAN.note.slice(1)}. Bold
        scores are level with the best on that benchmark. Scores are the percent
        of correct answers
        {f1.length > 0 &&
          `, except ${f1.map((b) => b.label).join(", ")} (F1 score)`}
        . Select a column to sort by it.
      </p>
    </>
  );
}
