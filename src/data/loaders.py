from __future__ import annotations

from datasets import load_dataset
from src.data.schemas import QAExample


def _join_context_parts(parts) -> str:
    if parts is None:
        return ""
    if isinstance(parts, str):
        return parts
    if isinstance(parts, list):
        flat = []
        for p in parts:
            if isinstance(p, list):
                flat.extend([str(x) for x in p])
            else:
                flat.append(str(p))
        return "\n".join(flat)
    return str(parts)


def load_triviaqa(split: str = "validation", limit: int | None = None) -> list[QAExample]:
    # streaming=True fetches rows on-the-fly — no full dataset download needed.
    ds = load_dataset("trivia_qa", "rc", split=split, streaming=True)
    examples = []
    for i, row in enumerate(ds):
        context = _join_context_parts(row.get("search_results", {}).get("search_context", []))
        answers = []
        answer_block = row.get("answer", {})
        if isinstance(answer_block, dict):
            aliases = answer_block.get("aliases", []) or []
            value = answer_block.get("value")
            if value:
                answers.append(str(value))
            answers.extend([str(a) for a in aliases])
        answers = list(dict.fromkeys([a for a in answers if a]))
        examples.append(
            QAExample(
                id=str(row.get("question_id", i)),
                dataset="triviaqa",
                question=row["question"],
                answers=answers,
                context=context,
                metadata={},
            )
        )
        if limit is not None and len(examples) >= limit:
            break
    return examples


def load_hotpotqa(split: str = "validation", limit: int | None = None) -> list[QAExample]:
    # streaming=True fetches rows on-the-fly — no full dataset download needed.
    ds = load_dataset("hotpot_qa", "distractor", split=split, streaming=True)
    examples = []
    for i, row in enumerate(ds):
        context_parts = []
        context = row.get("context", {})
        titles = context.get("title", []) if isinstance(context, dict) else []
        sentences = context.get("sentences", []) if isinstance(context, dict) else []
        for title, sent_list in zip(titles, sentences):
            joined = " ".join(sent_list)
            context_parts.append(f"{title}: {joined}")
        examples.append(
            QAExample(
                id=str(row.get("id", i)),
                dataset="hotpotqa",
                question=row["question"],
                answers=[str(row.get("answer", ""))],
                context="\n".join(context_parts),
                metadata={"level": row.get("level")},
            )
        )
        if limit is not None and len(examples) >= limit:
            break
    return examples
