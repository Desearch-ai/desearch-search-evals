export interface Scores {
  provider: string;
  score: number;
  level: boolean;
  margin: number;
  searches: number;
  tokens: number;
  search_s: number | null;
  task_s: number | null;
  cost: number | null;
  note?: string;
}

export interface Benchmark {
  id: string;
  label: string;
  metric: string;
  questions: number;
  browse: boolean;
  providers: Scores[];
}

export interface Summary {
  model: string;
  turns: number;
  prices?: Record<string, number>;
  footnote?: string;
  benchmarks: Benchmark[];
}

export interface Answer {
  answer: string;
  score: number;
  searches: number;
  turns: number;
  seconds: number;
}

export interface Question {
  id: string;
  question: string;
  answer: string;
  answers: Record<string, Answer>;
}

export interface QuestionFile {
  questions: Question[];
}

export interface Column {
  key: string;
  label: string;
  format: "percent" | "count" | "number" | "usd" | "seconds";
  lowerIsBetter?: boolean;
}

export interface Row {
  provider: string;
  note?: string;
  margin?: number;
  values: Record<string, number | null>;
}
