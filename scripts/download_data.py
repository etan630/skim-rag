from datasets import load_dataset


def main():
    load_dataset("mandarjoshi/trivia_qa", "rc")
    load_dataset("hotpotqa/hotpot_qa", "distractor")
    print("Datasets downloaded.")


if __name__ == "__main__":
    main()