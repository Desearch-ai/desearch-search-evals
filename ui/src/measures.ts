import { dollars, formatValue } from "./format";
import type { Scores } from "./types";

export interface Measure {
  id: string;
  label: string;
  note: string;
  value: (scores: Scores) => number | null;
  show: (value: number) => string;
  lowerIsBetter: boolean;
  benchmarks?: string[];
  scope?: string;
}

export const MEASURES: Measure[] = [
  {
    id: "index",
    label: "Index",
    note: "Mean of the DeepSearchQA, BrowseComp and AA-Omniscience scores",
    value: (s) => s.score * 100,
    show: (v) => formatValue(v, "number"),
    lowerIsBetter: false,
    benchmarks: ["dsqa", "browsecomp", "aa_omniscience"],
    scope:
      "Calculated like the Artificial Analysis Search Index, from the runs on this page.",
  },
  {
    id: "cost",
    label: "Cost",
    note: "Search cost of 1,000 questions, at list price",
    value: (s) => (s.cost == null ? null : s.cost * 1000),
    show: dollars,
    lowerIsBetter: true,
  },
  {
    id: "task_s",
    label: "Latency",
    note: "Time from question to answer",
    value: (s) => s.task_s,
    show: (v) => formatValue(v, "seconds"),
    lowerIsBetter: true,
  },
  {
    id: "searches",
    label: "Searches",
    note: "Searches per question",
    value: (s) => s.searches,
    show: (v) => formatValue(v, "number"),
    lowerIsBetter: true,
  },
  {
    id: "tokens",
    label: "Tokens",
    note: "Input tokens the model reads per question",
    value: (s) => s.tokens,
    show: (v) => formatValue(v, "count"),
    lowerIsBetter: true,
  },
  {
    id: "search_s",
    label: "Search speed",
    note: "Time of one search request",
    value: (s) => s.search_s,
    show: (v) => formatValue(v, "seconds"),
    lowerIsBetter: true,
  },
];
