import { useEffect, useState } from "react";
import { AlertCircle, Loader2 } from "lucide-react";
import { loadSummary } from "./data";
import type { Column, Row, Summary } from "./types";
import logo from "./assets/desearch-logo.png";
import { HeaderLinks } from "./components/HeaderLinks";
import { QuestionBrowser } from "./components/QuestionBrowser";
import { ResultsTable } from "./components/ResultsTable";
import { ScoreMatrix } from "./components/ScoreMatrix";

export default function App() {
  const [summary, setSummary] = useState<Summary | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    loadSummary()
      .then(setSummary)
      .catch((reason: unknown) => setError(String(reason)));
  }, []);

  return (
    <div className="app-shell">
      <header className="site-header">
        <div className="header-inner">
          <img src={logo} alt="Desearch" className="brand-logo" />
          <span className="header-divider" />
          <span className="header-product">Search evals</span>
          <HeaderLinks />
        </div>
      </header>

      <main id="main" className="page simple-page">
        <h1 className="simple-title">
          Which search API makes an AI agent most accurate?
        </h1>
        <p className="simple-lead">
          The same model answers the same questions with each provider's search.
          Only the search changes.
        </p>
        {error ? (
          <div className="state-panel" role="alert">
            <AlertCircle size={24} />
            <h2>Results unavailable</h2>
            <p>{error}</p>
          </div>
        ) : !summary ? (
          <section className="panel panel-loading" role="status">
            <Loader2 className="animate-spin" size={24} />
            <p>Loading results…</p>
          </section>
        ) : (
          <Results summary={summary} />
        )}
      </main>
    </div>
  );
}

const COLUMNS: Column[] = [
  { key: "score", label: "Score", format: "percent" },
  { key: "searches", label: "Searches", format: "number", lowerIsBetter: true },
  {
    key: "tokens",
    label: "Input tokens",
    format: "count",
    lowerIsBetter: true,
  },
  {
    key: "search_s",
    label: "Time per search",
    format: "seconds",
    lowerIsBetter: true,
  },
  {
    key: "task_s",
    label: "Time per question",
    format: "seconds",
    lowerIsBetter: true,
  },
  { key: "cost", label: "Search cost", format: "usd", lowerIsBetter: true },
];

function Results({ summary }: { summary: Summary }) {
  const first = summary.benchmarks[0];
  const [selected, setSelected] = useState(first.id);
  const benchmark = summary.benchmarks.find((b) => b.id === selected) ?? first;
  const rows: Row[] = benchmark.providers.map(
    ({
      provider,
      note,
      margin,
      score,
      searches,
      tokens,
      search_s,
      task_s,
      cost,
    }) => ({
      provider,
      note,
      margin,
      values: { score, searches, tokens, search_s, task_s, cost },
    }),
  );

  return (
    <div className="bench-content">
      <section className="panel" aria-label="All benchmarks">
        <ScoreMatrix
          benchmarks={summary.benchmarks}
          selected={benchmark.id}
          onSelect={setSelected}
        />
        <p className="matrix-key">
          Bold: the best score, or level with it. The gap is small enough to be
          chance.
        </p>
      </section>

      <section aria-labelledby="detail-title" key={benchmark.id}>
        <div className="detail-header">
          <h2 id="detail-title">{benchmark.label}</h2>
          <p>Averages per question, except time per search.</p>
        </div>
        <div className="panel">
          <ResultsTable rows={rows} columns={COLUMNS} />
        </div>
        {benchmark.browse && (
          <div className="browse">
            <h3 className="browse-title">Questions and answers</h3>
            <QuestionBrowser benchmark={benchmark.id} />
          </div>
        )}
      </section>
    </div>
  );
}
