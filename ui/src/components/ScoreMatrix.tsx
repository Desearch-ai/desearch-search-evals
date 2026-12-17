import { formatValue } from "../format";
import type { Benchmark } from "../types";
import { ProviderIdentity } from "./ProviderIdentity";

export function ScoreMatrix({
  benchmarks,
  selected,
  onSelect,
}: {
  benchmarks: Benchmark[];
  selected: string;
  onSelect: (id: string) => void;
}) {
  const providers = [
    ...new Set(benchmarks.flatMap((b) => b.providers.map((p) => p.provider))),
  ];

  return (
    <div
      className="table-scroll"
      role="region"
      aria-label="Scores"
      tabIndex={0}
    >
      <table className="matrix">
        <thead>
          <tr>
            <th scope="col">Benchmark</th>
            {providers.map((id) => (
              <th scope="col" key={id}>
                <ProviderIdentity id={id} />
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {benchmarks.map((b) => {
            return (
              <tr
                key={b.id}
                className={b.id === selected ? "is-selected" : undefined}
                onClick={() => onSelect(b.id)}
              >
                <th scope="row">
                  <button type="button" aria-pressed={b.id === selected}>
                    {b.label}
                  </button>
                  <small>
                    {b.questions.toLocaleString("en-US")} questions,{" "}
                    {b.metric === "F1 score"
                      ? b.metric
                      : b.metric.toLowerCase()}
                  </small>
                </th>
                {providers.map((id) => {
                  const found = b.providers.find((p) => p.provider === id);
                  const score = found?.score;
                  const classes = [
                    id === "desearch" && "is-desearch",
                    found?.level && "is-best",
                  ].filter(Boolean);
                  return (
                    <td key={id} className={classes.join(" ") || undefined}>
                      {score == null ? (
                        <span className="matrix-empty">Not run</span>
                      ) : (
                        <>
                          <strong>{formatValue(score, "percent")}</strong>
                          <span className="matrix-track" aria-hidden="true">
                            <span style={{ width: `${score * 100}%` }} />
                          </span>
                        </>
                      )}
                    </td>
                  );
                })}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
