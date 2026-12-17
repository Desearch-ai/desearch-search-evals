import type { Column } from "./types";

export function formatValue(
  value: number | null | undefined,
  format: Column["format"],
): string {
  if (value == null) return "—";
  if (format === "percent") return (value * 100).toFixed(1);
  if (format === "count") return Math.round(value).toLocaleString("en-US");
  if (format === "number") return value.toFixed(1);
  if (format === "usd") return dollars(value);
  return value.toFixed(value < 10 ? 2 : 0) + "s";
}

export const dollars = (value: number) =>
  "$" + value.toFixed(value < 10 ? 2 : 0).replace(/\.00$/, "");

/** The best value of a column, or null when the column has none. */
export function best(
  values: (number | null | undefined)[],
  lowerIsBetter = false,
): number | null {
  const known = values.filter((value) => value != null);
  if (!known.length) return null;
  return lowerIsBetter ? Math.min(...known) : Math.max(...known);
}
