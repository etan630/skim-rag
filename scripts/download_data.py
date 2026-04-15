from datasets import load_dataset


def main():
    load_dataset("trivia_qa", "rc")
    load_dataset("hotpot_qa", "distractor")
    print("Datasets downloaded.")


if __name__ == "__main__":
    main()