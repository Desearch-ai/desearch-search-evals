import { useEffect, useState } from "react";
import {
  AlertCircle,
  ChevronLeft,
  ChevronRight,
  Loader2,
  Search,
} from "lucide-react";
import { loadQuestions } from "../data";
import type { Question } from "../types";
import { Filters } from "./Filters";
import { QuestionCard } from "./QuestionCard";

const PAGE_SIZE = 20;

export function QuestionBrowser({ benchmark }: { benchmark: string }) {
  const [questions, setQuestions] = useState<Question[] | null>(null);
  const [error, setError] = useState("");
  const [search, setSearch] = useState("");
  const [page, setPage] = useState(1);

  useEffect(() => {
    let live = true;
    loadQuestions(benchmark)
      .then((found) => live && setQuestions(found))
      .catch((reason: unknown) => live && setError(String(reason)));
    return () => {
      live = false;
    };
  }, [benchmark]);

  if (error)
    return (
      <div className="state-panel" role="alert">
        <AlertCircle size={24} />
        <p>{error}</p>
      </div>
    );
  if (!questions)
    return (
      <div className="state-panel questions-loading" role="status">
        <Loader2 className="animate-spin" size={22} />
        <p>Loading questions…</p>
      </div>
    );

  const wanted = search.toLowerCase().trim();
  const found = questions.filter((q) =>
    (q.question + " " + q.id).toLowerCase().includes(wanted),
  );
  const pages = Math.max(1, Math.ceil(found.length / PAGE_SIZE));

  return (
    <>
      <Filters
        search={search}
        setSearch={(value) => {
          setSearch(value);
          setPage(1);
        }}
        totalCount={questions.length}
        visibleCount={found.length}
      />
      <div className="question-list">
        {found.slice((page - 1) * PAGE_SIZE, page * PAGE_SIZE).map((q) => (
          <QuestionCard key={q.id} question={q} />
        ))}
      </div>
      {!found.length && (
        <div className="state-panel">
          <Search size={25} />
          <p>No matching questions.</p>
        </div>
      )}
      {pages > 1 && (
        <nav className="pagination" aria-label="Question pages">
          <button
            className="button secondary"
            disabled={page === 1}
            onClick={() => setPage(page - 1)}
          >
            <ChevronLeft size={15} />
            Previous
          </button>
          <span>
            Page {page} of {pages}
          </span>
          <button
            className="button secondary"
            disabled={page === pages}
            onClick={() => setPage(page + 1)}
          >
            Next
            <ChevronRight size={15} />
          </button>
        </nav>
      )}
    </>
  );
}
