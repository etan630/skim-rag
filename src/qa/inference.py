from src.qa.model import QAModel


def run_qa(model: QAModel, question: str, context: str) -> str:
    return model.answer(question, context)