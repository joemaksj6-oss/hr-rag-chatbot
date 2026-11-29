"""Question -> hybrid retrieval -> parent text -> Llama answer (streamed)."""

from __future__ import annotations

from typing import Iterator

from .retriever import HybridParentRetriever, Retrieval

SYSTEM_PROMPT = """You are an HR policy assistant for employees.
Answer ONLY from the numbered policy excerpts provided.
- If the excerpts do not contain the answer, say you could not find it in the HR policy and suggest contacting HR. Never guess.
- Be concise and specific: include exact numbers, durations, amounts and conditions.
- Cite the excerpts you used like [1] or [2][3] right after the statement they support.
- Mention exceptions and approval requirements when they are relevant.
- Do not give legal advice; for personal situations suggest confirming with HR.
- Reply in the same language the employee used."""

NOT_FOUND = "I couldn't find anything about this in the HR policy documents. Please contact HR for help."


def build_context(retrieval: Retrieval) -> str:
    return "\n\n".join(
        f"[{i}] ({p.source} > {p.section})\n{p.text}" for i, p in enumerate(retrieval.parents, 1)
    )


def build_messages(question: str, retrieval: Retrieval, history: list[dict] | None = None,
                   max_history: int = 4) -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for turn in (history or [])[-max_history:]:
        if turn.get("role") in ("user", "assistant") and turn.get("content"):
            messages.append({"role": turn["role"], "content": turn["content"]})
    messages.append({
        "role": "user",
        "content": f"Policy excerpts:\n\n{build_context(retrieval)}\n\nEmployee question: {question}",
    })
    return messages


class HRChatbot:
    def __init__(self, retriever: HybridParentRetriever, llm):
        self.retriever, self.llm = retriever, llm

    def retrieve(self, question: str) -> Retrieval:
        return self.retriever.retrieve(question)

    def stream_answer(self, question: str, retrieval: Retrieval, history: list[dict] | None = None) -> Iterator[str]:
        """Yield the answer piece by piece. Without an LLM key, show the retrieved sections instead."""
        if not retrieval.parents:
            yield NOT_FOUND
            return
        if not self.llm.configured:
            yield ("_No LLM key is set, so here are the most relevant policy sections instead "
                   "(add GROQ_API_KEY to get written answers)._\n\n")
            for i, p in enumerate(retrieval.parents, 1):
                yield f"**[{i}] {p.section}**\n\n{p.text}\n\n"
            return
        yield from self.llm.stream(build_messages(question, retrieval, history))

    def ask(self, question: str, history: list[dict] | None = None) -> tuple[str, Retrieval]:
        retrieval = self.retrieve(question)
        return "".join(self.stream_answer(question, retrieval, history)), retrieval
