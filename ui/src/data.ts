import type { Question, QuestionFile, Summary } from "./types";

async function read<T>(name: string): Promise<T> {
  const response = await fetch(import.meta.env.BASE_URL + "data/" + name, {
    cache: "no-cache",
  });
  if (!response.ok)
    throw new Error(`Could not load ${name} (${response.status}).`);
  return response.json();
}

export const loadSummary = () => read<Summary>("summary.json");

export const loadQuestions = async (id: string): Promise<Question[]> =>
  (await read<QuestionFile>(id + ".json")).questions;
