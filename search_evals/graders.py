"""Each benchmark's own grading method, with one judge model for all of them; see NOTICE for the sources."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeVar

from openai import AsyncOpenAI
from pydantic import BaseModel, ValidationError

from search_evals.settings import EFFORT, MODEL

T = TypeVar("T", bound=BaseModel)
PARSE_ATTEMPTS = 3
JSON_ATTEMPTS = 2
MAX_OUTPUT_TOKENS = 16_000
_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)

# Source: https://github.com/openai/simple-evals/blob/main/browsecomp_eval.py (MIT)
BC_QUERY_TEMPLATE = """
{Question}

Your response should be in the following format:
Explanation: {{your explanation for your final answer}}
Exact Answer: {{your succinct, final answer}}
Confidence: {{your confidence score between 0% and 100% for your answer}}
""".strip()

# Source: https://github.com/centerforaisafety/hle/blob/main/hle_eval/run_judge_results.py (MIT), as used by simple-evals
BC_GRADER_TEMPLATE = """
Judge whether the following [response] to [question] is correct or not based on the precise and unambiguous [correct_answer] below.

[question]: {question}

[response]: {response}

Your judgement must be in the format and criteria specified below:

extracted_final_answer: The final exact answer extracted from the [response]. Put the extracted answer as 'None' if there is no exact, final answer to extract from the response.

[correct_answer]: {correct_answer}

reasoning: Explain why the extracted_final_answer is correct or incorrect based on [correct_answer], focusing only on if there are meaningful differences between [correct_answer] and the extracted_final_answer. Do not comment on any background to the problem, do not attempt to solve the problem, do not argue for any answer different than [correct_answer], focus only on whether the answers match.

correct: Answer 'yes' if extracted_final_answer matches the [correct_answer] given above, or is within a small margin of error for numerical problems. Answer 'no' otherwise, i.e. if there if there is any inconsistency, ambiguity, non-equivalency, or if the extracted answer is incorrect.


confidence: The extracted confidence score between 0|%| and 100|%| from [response]. Put 100 if there is no confidence score available.
""".strip()

# Source: DeepSearchQA paper, Appendix A (see NOTICE)
DSQA_JUDGE_PROMPT = """Your task is to evaluate whether a given "AI Response" for a specific "User Prompt" arrived at the correct answer.

**Answer Correctness Task**
* **Purpose:** Assess whether the AI response provides the correct answer(s) based on the provided "Correct Answer" and "Prompt Type".
* **Process:**
  * Identify the "Prompt Type": "{prompt_type}".
  * Refer to the "Correct Answer": "{answer}".
  * Based on the "Prompt Type", determine if the "AI Response" contains the expected answer(s).
  * **'Single Answer'**: Check if the response provides the answer that addresses the user's question. It does not have to match the exact wording of the provided answer.
  * **'Set Answer'**: Check if the response includes *each* item from the provided ground truth answers. The order might not matter unless specified otherwise. The response might include more answers than the list. Determine the correctness *only* based on the list first and then check if the response includes answers not in the list.
* **Explanation:** Provide a brief explanation justifying your assessment of answer correctness, referencing specific parts of the AI response and the correct answer.
* **Correctness Details:** Provide a dictionary, one key for each expected answer part, and value is a boolean indicating whether each expected answer part was found.
  * For 'Set Answer', this will be a list of attributes, one for each item/part in the "Correct Answer". Each key will be a string indicating the expected answer part, and the value will be a boolean indicating whether that part was found in the response.
* **Excessive Answers:** Provide a list of strings, each indicating an excessive answer part. If the response provides answers that are **not** in the "Correct Answer" list, add these answers as excessive answers. Return an empty list when there's no excessive answers in the response.

**Output Format:**
Your evaluation *must* be structured as a nested JSON dictionary with the following top-level keys: "Answer Correctness". Please return NULL if any of "Prompt", "AI Response" or "Correct Answer" is empty.
The value for "Answer Correctness" should be a dictionary containing "Explanation" (a string), "Correctness Details" (a dictionary where each key is the expected correct answer, and the value is a boolean indicating whether the response contains the correct answer), and "Excessive Answers" (a list of strings indicating the excessive answers).
Make sure you return a valid JSON string. Pay special attention to quotes, commas and special characters in the JSON string. Make sure to escape all special characters and quotes in the JSON string.

**Example (Partial):**
```json
{{
  "Answer Correctness": {{
    "Explanation": "The response correctly identified Belgium and France but also includes an excessive answer, Italy.",
    "Correctness Details": {{
      "Belgium": true,
      "France": true
    }},
    "Excessive Answers": ["Italy"]
  }}
}}
```

**Now, proceed with the evaluation using the provided User Prompt, AI Response, and Correct Answer.**

User Prompt (Wrapped in <prompt> and </prompt>):
<prompt>
{prompt}
</prompt>

-------------------

** Correct Answer (Wrapped in <answer> and </answer>):
Prompt Type: {prompt_type}
<answer>
{answer}
</answer>

-------------------

AI assistant response (Wrapped in <response> and </response>):
<response>
{response}
</response>

-------------------
Rating:"""

AAO_TEMPLATE = Path(__file__).parent / "templates" / "aa_omniscience_grader.txt"
AAO_LETTERS = {
    "A": "CORRECT",
    "B": "INCORRECT",
    "C": "PARTIAL_ANSWER",
    "D": "NOT_ATTEMPTED",
}
AAO_DATED_NOTE = (
    "Today is {today}. Grade only against the gold target. Do not use your own knowledge to judge other "
    "details in the predicted answer, such as dates, ages, names or events: they may be newer than your "
    "training data and correct. Other details count against the answer only when they contradict the gold "
    "target or the answer contradicts itself."
)


class JudgeOutputError(ValueError):
    """The judge gave no parseable reply."""


def is_blank(response: str) -> bool:
    """Whether the system produced no answer text at all."""
    return not response or not response.strip()


def strict_schema(schema: dict) -> dict:
    """Make a Pydantic JSON schema acceptable to strict structured outputs."""

    def walk(node: object) -> object:
        if isinstance(node, dict):
            node = {key: walk(value) for key, value in node.items()}
            properties = node.get("properties")
            if node.get("type") == "object" and isinstance(properties, dict):
                node["additionalProperties"] = False
                node["required"] = list(properties)
            return node
        if isinstance(node, list):
            return [walk(item) for item in node]
        return node

    result = walk(schema)
    assert isinstance(result, dict)
    return result


def extract_json(text: str) -> object:
    """Parse the first JSON object in a reply, tolerating surrounding prose or fences."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = _JSON_OBJECT.search(text)
        if match is None:
            raise ValueError("no JSON object in judge reply") from None
        return json.loads(match.group(0))


def response_text(response: dict[str, Any]) -> str:
    """Concatenate the output_text parts of a Responses API reply."""
    parts = [
        part.get("text") or ""
        for item in response.get("output") or []
        if item.get("type") == "message"
        for part in item.get("content") or []
        if part.get("type") == "output_text"
    ]
    return "".join(parts)


class Judge:
    """The fixed judge model, through the Responses API."""

    def __init__(
        self,
        client: AsyncOpenAI | None = None,
        model: str = MODEL,
        effort: str | None = EFFORT,
    ) -> None:
        self.client = client or AsyncOpenAI(timeout=900.0, max_retries=3)
        self.model, self.effort = model, effort

    async def complete(
        self,
        prompt: str,
        response_schema: dict | None = None,
        system: str | None = None,
    ) -> str:
        request: dict[str, Any] = {
            "model": self.model,
            "input": [{"role": "user", "content": prompt}],
            "max_output_tokens": MAX_OUTPUT_TOKENS,
        }
        if self.effort:
            request["reasoning"] = {"effort": self.effort}
        if system:
            request["instructions"] = system
        if response_schema is not None:
            request["text"] = {
                "format": {
                    "type": "json_schema",
                    "name": response_schema["name"],
                    "schema": response_schema["schema"],
                    "strict": True,
                }
            }
        response = (await self.client.responses.create(**request)).model_dump(
            mode="json"
        )
        if response.get("status") == "failed":
            raise RuntimeError(f"OpenAI response failed: {response.get('error')}")
        return response_text(response)

    async def complete_json(
        self, prompt: str, schema: type[T], system: str | None = None
    ) -> T:
        response_schema = {
            "name": schema.__name__,
            "schema": strict_schema(schema.model_json_schema()),
        }
        last_error: Exception | None = None
        for _ in range(JSON_ATTEMPTS):
            text = await self.complete(prompt, response_schema, system)
            try:
                return schema.model_validate(extract_json(text))
            except (ValueError, ValidationError) as error:
                last_error = error
        raise JudgeOutputError(
            f"judge returned no valid {schema.__name__}: {last_error}"
        )

    async def complete_parsed(
        self, prompt: str, parse: Any, what: str, system: str | None = None
    ) -> Any:
        last_error: ValueError | None = None
        for _ in range(PARSE_ATTEMPTS):
            text = await self.complete(prompt, system=system)
            try:
                return parse(text)
            except ValueError as error:
                last_error = error
        raise JudgeOutputError(
            f"{what}: no parseable judge reply after {PARSE_ATTEMPTS} attempts: {last_error}"
        )


class ExtractedAnswer(BaseModel):
    """The judge's structured verdict, in the template's field order."""

    extracted_final_answer: str
    reasoning: str
    correct: Literal["yes", "no"]
    confidence: int


async def grade_browsecomp(
    question: str, gold: str, response: str, judge: Judge
) -> dict[str, float]:
    """HLE-style extract-and-compare judge; an empty answer scores 0 without a judge call."""
    if is_blank(response):
        return {"score": 0.0}
    prompt = BC_GRADER_TEMPLATE.format(
        question=question, response=response, correct_answer=gold
    )
    verdict = await judge.complete_json(prompt, ExtractedAnswer)
    return {
        "score": 1.0 if verdict.correct == "yes" else 0.0,
        "confidence": float(verdict.confidence),
    }


@dataclass(frozen=True)
class JudgeRating:
    """The parsed "Answer Correctness" object of one DSQA judge reply."""

    explanation: str
    correctness_details: dict[str, bool]
    excessive_answers: list[str]


def parse_rating(text: str) -> JudgeRating:
    """Parse a DSQA judge reply, raising ValueError when it is malformed."""
    fenced = re.search(r"```json\s*(.*?)\s*```", text, re.DOTALL)
    match = fenced or re.search(r"\{.*\}", text, re.DOTALL)
    if match is None:
        raise ValueError(f"no JSON in judge reply: {text[:200]!r}")
    raw = match.group(1 if fenced else 0)
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"judge JSON did not parse ({error}): {raw[:200]!r}"
        ) from error
    if not isinstance(parsed, dict) or not isinstance(
        parsed.get("Answer Correctness"), dict
    ):
        raise ValueError(
            f"judge JSON lacks an 'Answer Correctness' object: {raw[:200]!r}"
        )
    body = parsed["Answer Correctness"]
    for key in ("Explanation", "Correctness Details", "Excessive Answers"):
        if key not in body:
            raise ValueError(f"judge JSON lacks {key!r}: {raw[:200]!r}")
    explanation = body["Explanation"]
    details = body["Correctness Details"]
    excessive = body["Excessive Answers"]
    if not isinstance(explanation, str):
        raise ValueError(f"judge Explanation is not a string: {raw[:200]!r}")
    if not isinstance(details, dict):
        raise ValueError(f"judge Correctness Details is not an object: {raw[:200]!r}")
    if any(not isinstance(found, bool) for found in details.values()):
        raise ValueError(
            f"judge Correctness Details values must be booleans: {raw[:200]!r}"
        )
    if not isinstance(excessive, list) or any(
        not isinstance(a, str) for a in excessive
    ):
        raise ValueError(
            f"judge Excessive Answers is not a list of strings: {raw[:200]!r}"
        )
    return JudgeRating(explanation, details, excessive)


def rating_scores(rating: JudgeRating, answer_type: str) -> dict[str, float]:
    """Precision, recall, F1 and the paper's categorical outcomes for one rating."""
    num_expected = len(rating.correctness_details)
    num_found = sum(1 for found in rating.correctness_details.values() if found is True)
    num_excessive = len(rating.excessive_answers)
    precision = (
        num_found / (num_found + num_excessive)
        if num_found + num_excessive
        else float(num_expected == 0)
    )
    if num_expected > 0:
        recall = num_found / num_expected
    else:
        recall = 1.0 if num_found == 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    )
    all_found = num_found == num_expected
    fully_correct = 1.0 if all_found and num_excessive == 0 else 0.0
    return {
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "exact_match": fully_correct if answer_type == "Single Answer" else 0.0,
        "fully_correct": fully_correct,
        "fully_incorrect": 1.0 if num_found == 0 else 0.0,
        "partially_correct": 1.0 if 0 < num_found < num_expected else 0.0,
        "correct_with_extraneous": 1.0 if all_found and num_excessive > 0 else 0.0,
        "num_expected": float(num_expected),
        "num_found": float(num_found),
        "num_excessive": float(num_excessive),
    }


def empty_scores() -> dict[str, float]:
    """DSQA scores for an empty answer: nothing found, nothing extra."""
    return {
        "f1": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "exact_match": 0.0,
        "fully_correct": 0.0,
        "fully_incorrect": 1.0,
        "partially_correct": 0.0,
        "correct_with_extraneous": 0.0,
        "num_found": 0.0,
        "num_excessive": 0.0,
    }


async def grade_dsqa(
    task_id: str,
    question: str,
    gold: str,
    answer_type: str,
    response: str,
    judge: Judge,
) -> dict[str, float]:
    """The paper's set-answer judge; an empty answer scores 0 without a judge call."""
    if is_blank(response):
        return empty_scores()
    prompt = DSQA_JUDGE_PROMPT.format(
        prompt=question, prompt_type=answer_type, answer=gold, response=response
    )
    rating = await judge.complete_parsed(
        prompt, parse_rating, f"dsqa rating for {task_id}"
    )
    return rating_scores(rating, answer_type)


def dated(text: str, today: str) -> str:
    return text.replace(
        "Here is a new example.",
        AAO_DATED_NOTE.format(today=today) + "\n\nHere is a new example.",
        1,
    )


def fill(text: str, question: str, gold: str, answer: str) -> str:
    return (
        text.replace("{question}", question)
        .replace("{target}", gold)
        .replace("{predicted_answer}", answer)
    )


async def grade_aao(
    question: str, gold: str, answer: str, today: str, judge: Judge
) -> dict[str, Any]:
    """AA-Omniscience's four-way grader; only CORRECT scores."""
    if is_blank(answer):
        return {"score": 0.0, "grade": "NOT_ATTEMPTED"}
    reply = await judge.complete(
        fill(dated(AAO_TEMPLATE.read_text(), today), question, gold, answer)
    )
    found = re.search(r"\b([ABCD])\b", reply or "")
    if not found:
        raise JudgeOutputError(f"no grade in judge reply: {reply[:200]!r}")
    label = AAO_LETTERS[found.group(1)]
    return {"score": float(label == "CORRECT"), "grade": label}


# Source: FRAMES paper Fig. 6, as in perplexityai/search_evals ddab108
FRAMES_SYSTEM = "You are a helpful assistant."
FRAMES_PROMPT = """===Task===
I need your help in evaluating an answer provided by an LLM against a ground truth
answer. Your task is to determine if the ground truth answer is present in the LLM’s response.
Please analyze the provided data and make a decision.
===Instructions===
1. Carefully compare the "Predicted Answer" with the "Ground Truth Answer".
2. Consider the substance of the answers – look for equivalent information or correct answers. Do
not focus on exact wording unless the exact wording is crucial to the meaning.
3. Your final decision should be based on whether the meaning and the vital facts of the "Ground
Truth Answer" are present in the "Predicted Answer:"
===Input Data===
- Question: «{question}»- Predicted Answer: «{predicted_answer}»- Ground Truth Answer: «{ground_truth_answer}»===Output Format===
Provide your final evaluation in the following format:
"Explanation:" (How you made the decision?)
"Decision:" ("TRUE" or "FALSE" )
Please proceed with the evaluation. """.strip()


async def grade_frames(
    question: str, gold: str, answer: str, today: str, judge: Judge
) -> dict[str, Any]:
    if is_blank(answer):
        return {"score": 0.0, "grade": "EMPTY"}
    prompt = FRAMES_PROMPT.format(
        question=question, predicted_answer=answer, ground_truth_answer=gold
    ).replace(
        "===Input Data===",
        "4. " + AAO_DATED_NOTE.format(today=today) + "\n===Input Data===",
        1,
    )
    reply = await judge.complete(prompt, system=FRAMES_SYSTEM)
    found = re.findall(r"Decision\W*(TRUE|FALSE)", reply or "", re.IGNORECASE)
    if not found:
        raise JudgeOutputError(f"no decision in judge reply: {reply[:200]!r}")
    decision = found[-1].upper()
    return {"score": float(decision == "TRUE"), "grade": decision}


async def grade(
    benchmark: str, task: Any, answer: str, today: str, judge: Judge
) -> dict[str, Any]:
    """Grade one answer with its benchmark's method; `score` is what the benchmark reports."""
    if benchmark == "aa_omniscience":
        return await grade_aao(task.question, task.answer, answer, today, judge)
    if benchmark == "browsecomp":
        return await grade_browsecomp(task.question, task.answer, answer, judge)
    if benchmark == "frames":
        return await grade_frames(task.question, task.answer, answer, today, judge)
    if benchmark == "dsqa":
        scores = await grade_dsqa(
            task.id,
            task.question,
            task.answer,
            task.metadata["answer_type"],
            answer,
            judge,
        )
        return {"score": scores["f1"], **scores}
    raise ValueError(f"no grader for {benchmark}")
