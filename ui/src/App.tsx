import { useEffect, useState } from "react";
import { AlertCircle, Loader2 } from "lucide-react";
import { loadSummary } from "./data";
import type { Summary } from "./types";
import logo from "./assets/desearch-logo.png";
import { HeaderLinks } from "./components/HeaderLinks";
import { QuestionBrowser } from "./components/QuestionBrowser";
import { averages } from "./average";
import { MEASURES } from "./measures";
import { providerName } from "./providers";
import { Pills } from "./components/Pills";
import { OverallChart } from "./components/OverallChart";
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

function Results({ summary }: { summary: Summary }) {
  const { benchmarks } = summary;
  const browsable = benchmarks.filter((b) => b.browse);
  const [browsed, setBrowsed] = useState(browsable[0]?.id);
  const [chosen, setChosen] = useState(MEASURES[0].id);
  const measure = MEASURES.find((m) => m.id === chosen) ?? MEASURES[0];
  const { rows, shared, missing } = averages(benchmarks);
  const base =
    shared.length === benchmarks.length
      ? `Mean of all ${benchmarks.length} benchmarks.`
      : `Mean of the ${shared.length} benchmarks every provider has run.`;
  const leftOut = missing.length
    ? ` Left out until every benchmark is run: ${missing.map(providerName).join(", ")}.`
    : "";
  const measured = rows.filter((row) => measure.value(row) != null);
  const unmeasured = rows
    .filter((row) => measure.value(row) == null)
    .map((row) => providerName(row.provider));
  const notMeasured = unmeasured.length
    ? ` Not measured for: ${unmeasured.join(", ")}.`
    : "";

  return (
    <div className="bench-content">
      <section className="panel" aria-label="Score by benchmark">
        <ScoreMatrix benchmarks={benchmarks} prices={summary.prices ?? {}} />
        {summary.footnote && <p className="matrix-note">{summary.footnote}</p>}
      </section>

      <section aria-labelledby="overall-title">
        <div className="detail-header">
          <h2 id="overall-title">Overall</h2>
        </div>
        <Pills
          label="Measure"
          options={MEASURES}
          value={chosen}
          onChange={setChosen}
        />
        <OverallChart
          rows={measured}
          measure={measure}
          scope={base + leftOut + notMeasured}
        />
      </section>

      {browsed && (
        <section aria-labelledby="browse-title">
          <div className="detail-header">
            <h2 id="browse-title">Questions and answers</h2>
            <p>Every question, with each provider's answer.</p>
          </div>
          <Pills
            label="Benchmark"
            options={browsable.map((b) => ({ id: b.id, label: b.label }))}
            value={browsed}
            onChange={setBrowsed}
          />
          <QuestionBrowser benchmark={browsed} key={browsed} />
        </section>
      )}
    </div>
  );
}
