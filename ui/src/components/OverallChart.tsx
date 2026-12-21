import { ArrowDown, ArrowUp } from "lucide-react";
import type { Measure } from "../measures";
import type { Scores } from "../types";
import { ProviderIdentity } from "./ProviderIdentity";

export function OverallChart({
  rows,
  measure,
  scope,
}: {
  rows: Scores[];
  measure: Measure;
  scope: string;
}) {
  const bars = rows
    .map((row) => ({ id: row.provider, value: measure.value(row) ?? 0 }))
    .sort((a, b) =>
      measure.lowerIsBetter ? a.value - b.value : b.value - a.value,
    );
  const full = Math.max(...bars.map((bar) => bar.value));
  const Arrow = measure.lowerIsBetter ? ArrowDown : ArrowUp;

  return (
    <div className="overall panel">
      <div className="overall-head">
        <span>{measure.note}</span>
        <span className="overall-hint">
          <Arrow size={12} aria-hidden="true" />
          {measure.lowerIsBetter ? "Lower is better" : "Higher is better"}
        </span>
      </div>
      <ol>
        {bars.map((bar, i) => (
          <li
            key={bar.id}
            className={bar.id === "desearch" ? "is-desearch" : undefined}
          >
            <ProviderIdentity id={bar.id} />
            <span className="overall-track" aria-hidden="true">
              <span style={{ width: (bar.value / full) * 100 + "%" }} />
            </span>
            <strong className={i === 0 ? "is-best" : undefined}>
              {measure.show(bar.value)}
            </strong>
          </li>
        ))}
      </ol>
      <p className="overall-scope">{scope}</p>
    </div>
  );
}
