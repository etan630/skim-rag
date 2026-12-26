def build_qa_prompt(question: str, context: str) -> str:
    return (
        "Answer the question using only the provided context. "
        "If the answer is not in the context, say 'unknown'.\n\n"
        f"Question: {question}\n\n"
        f"Context:\n{context}\n\n"
        "Answer:"
    )