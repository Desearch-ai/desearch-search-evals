import { dollars, formatValue } from "../format";
import type { Benchmark } from "../types";
import { ProviderIdentity } from "./ProviderIdentity";

export function ScoreMatrix({
  benchmarks,
  prices,
}: {
  benchmarks: Benchmark[];
  prices: Record<string, number>;
}) {
  const providers = [
    ...new Set(benchmarks.flatMap((b) => b.providers.map((p) => p.provider))),
  ];

  return (
    <div
      className="table-scroll"
      role="region"
      aria-label="Score by benchmark"
      tabIndex={0}
    >
      <table className="matrix">
        <thead>
          <tr>
            <th scope="col">Benchmark</th>
            {providers.map((id) => (
              <th scope="col" key={id}>
                <ProviderIdentity
                  id={id}
                  note={
                    prices[id]
                      ? dollars(prices[id] * 1000) + " / 1k searches"
                      : undefined
                  }
                />
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {benchmarks.map((b) => (
            <tr key={b.id}>
              <th scope="row">
                <span className="matrix-name">{b.label}</span>
                <small>
                  {b.questions.toLocaleString("en-US")} questions,{" "}
                  {b.metric === "F1 score" ? b.metric : b.metric.toLowerCase()}
                </small>
              </th>
              {providers.map((id) => {
                const found = b.providers.find((p) => p.provider === id);
                const classes = [
                  id === "desearch" && "is-desearch",
                  found?.level && "is-best",
                ].filter(Boolean);

                return (
                  <td key={id} className={classes.join(" ") || undefined}>
                    {found ? (
                      <>
                        <strong>{formatValue(found.score, "percent")}</strong>
                        <span className="matrix-track" aria-hidden="true">
                          <span style={{ width: found.score * 100 + "%" }} />
                        </span>
                      </>
                    ) : (
                      <span className="matrix-empty">Not run</span>
                    )}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
