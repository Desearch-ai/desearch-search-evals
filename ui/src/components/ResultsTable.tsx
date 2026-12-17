import { best, formatValue } from "../format";
import type { Column, Row } from "../types";
import { ProviderIdentity } from "./ProviderIdentity";

export function ResultsTable({
  rows,
  columns,
}: {
  rows: Row[];
  columns: Column[];
}) {
  const lead = columns[0].key;
  const sorted = [...rows].sort(
    (a, b) => (b.values[lead] ?? -1) - (a.values[lead] ?? -1),
  );
  const tops = columns.map(({ key, lowerIsBetter }) =>
    best(
      rows.map((row) => row.values[key]),
      lowerIsBetter,
    ),
  );

  return (
    <div
      className="table-scroll"
      role="region"
      aria-label="Provider scores"
      tabIndex={0}
    >
      <table className="score-table results-table">
        <thead>
          <tr>
            <th scope="col">Provider</th>
            {columns.map((column) => (
              <th scope="col" key={column.key}>
                {column.label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {sorted.map((row) => (
            <tr key={row.provider}>
              <th scope="row">
                <ProviderIdentity id={row.provider} note={row.note} />
              </th>
              {columns.map(({ key, format }, index) => {
                const value = row.values[key];
                const top = value != null && value === tops[index];
                return (
                  <td key={key} className={top ? "best" : undefined}>
                    {key === lead ? (
                      <div className="score-cell">
                        <span className="mini-track" aria-hidden="true">
                          <span style={{ width: (value ?? 0) * 100 + "%" }} />
                        </span>
                        <strong>{formatValue(value, format)}</strong>
                        {row.margin != null && (
                          <span className="score-margin">
                            ±{(row.margin * 100).toFixed(1)}
                          </span>
                        )}
                      </div>
                    ) : (
                      formatValue(value, format)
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
