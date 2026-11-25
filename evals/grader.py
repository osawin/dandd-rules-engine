"""
Two-stage grader:
  1. Fast string checks (must_contain / must_not_contain) — free, instant.
  2. LLM judge (Haiku 5.5) — rates the answer 1-5 and explains why.

The final verdict is PASS / PARTIAL / FAIL based on both stages.
"""

import anthropic

_GRADER_MODEL = "claude-haiku-5-5"
_GRADER_PROMPT = """\
You are grading an answer from a D&D rules assistant.

Question: {question}
{notes_section}Answer: {answer}

Rate the answer on a scale of 1–5:
5 = fully correct, complete, and directly addresses the question
4 = mostly correct with minor omissions or imprecision
3 = partially correct but missing important details
2 = mostly wrong or incomplete
1 = wrong or the system said it couldn't find the answer when it should have

Respond in exactly this format (nothing else):
SCORE: <1-5>
REASON: <one sentence>"""


def string_check(answer: str, must_contain: list[str], must_not_contain: list[str]) -> tuple[bool, bool, list[str]]:
    """Returns (contains_pass, not_contains_pass, missing_items)."""
    answer_lower = answer.lower()
    missing = [m for m in must_contain if m.lower() not in answer_lower]
    forbidden = [m for m in must_not_contain if m.lower() in answer_lower]
    return len(missing) == 0, len(forbidden) == 0, missing + [f"SHOULD NOT contain: {f}" for f in forbidden]


def llm_grade(client: anthropic.Anthropic, question: str, answer: str, notes: str = "") -> tuple[int, str]:
    """Returns (score 1-5, reason string)."""
    notes_section = f"Grading note: {notes}\n\n" if notes else ""
    response = client.messages.create(
        model=_GRADER_MODEL,
        max_tokens=2048,
        messages=[{
            "role": "user",
            "content": _GRADER_PROMPT.format(question=question, notes_section=notes_section, answer=answer),
        }],
    )
    text_block = next((b for b in response.content if hasattr(b, "text")), None)
    if not text_block:
        return 3, "(grader produced no text response)"
    text = text_block.text.strip()
    score, reason = 3, text
    for line in text.splitlines():
        if line.startswith("SCORE:"):
            try:
                score = int(line.split(":", 1)[1].strip())
            except ValueError:
                pass
        elif line.startswith("REASON:"):
            reason = line.split(":", 1)[1].strip()
    return score, reason


def verdict(string_pass: bool, llm_score: int) -> str:
    if not string_pass:
        return "FAIL"
    if llm_score >= 4:
        return "PASS"
    if llm_score >= 3:
        return "PARTIAL"
    return "FAIL"
