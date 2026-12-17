import { Check, Minus } from "lucide-react";
import { providerName } from "../providers";
import type { Answer } from "../types";

function verdict(score: number): string {
  if (score >= 1) return "Correct";
  return score > 0 ? `Partly, ${(score * 100).toFixed(0)}` : "Wrong";
}

export function AnswerList({ answers }: { answers: Record<string, Answer> }) {
  return (
    <div className="answer-list">
      {Object.entries(answers).map(([provider, given]) => (
        <div key={provider} className="answer-row">
          <span className="answer-provider">{providerName(provider)}</span>
          <span className={"verdict " + (given.score >= 1 ? "positive" : "")}>
            {given.score >= 1 ? <Check size={12} /> : <Minus size={12} />}
            {verdict(given.score)}
          </span>
          <span className="answer-value">
            {given.answer || "No answer submitted"}
          </span>
          <span className="answer-meta">
            {given.searches} searches · {given.turns} turns ·{" "}
            {given.seconds.toFixed(0)}s
          </span>
        </div>
      ))}
    </div>
  );
}
