"""
For the first version, retrieval is assumed to be baked into the dataset context.
Later, this file can contain retriever logic if you move to full RAG.
"""


def build_context(example) -> str:
    return example.context