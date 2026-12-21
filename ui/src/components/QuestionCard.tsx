import { useState } from "react";
import { ChevronDown, Quote } from "lucide-react";
import type { Question } from "../types";
import { AnswerList } from "./AnswerList";

export function QuestionCard({ question }: { question: Question }) {
  const [open, setOpen] = useState(false);

  return (
    <details
      open={open}
      onToggle={(event) => setOpen(event.currentTarget.open)}
      className="question-card"
    >
      <summary className="question-summary">
        <span className="question-title">{question.question}</span>
        <ChevronDown size={17} className="disclosure-icon" />
      </summary>
      {open && (
        <div className="question-body">
          <div className="reference-answer">
            <div className="eyebrow">
              <Quote size={13} />
              Verified answer
            </div>
            <p className="answer-value">{question.answer}</p>
          </div>
          <AnswerList answers={question.answers} />
        </div>
      )}
    </details>
  );
}
