import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.loaders import load_triviaqa, load_hotpotqa
from src.data.preprocess import preprocess_examples
from src.utils.io import write_json


def serialize_examples(examples):
    return [
        {
            "id": x.id,
            "dataset": x.dataset,
            "question": x.question,
            "answers": x.answers,
            "context": x.context,
            "metadata": x.metadata,
        }
        for x in examples
    ]


def main():
    trivia = preprocess_examples(load_triviaqa(limit=50))
    hotpot = preprocess_examples(load_hotpotqa(limit=50))
    write_json(serialize_examples(trivia), "data/processed/triviaqa/validation_50.json")
    write_json(serialize_examples(hotpot), "data/processed/hotpotqa/validation_50.json")
    print("Preprocessed datasets saved.")


if __name__ == "__main__":
    main()