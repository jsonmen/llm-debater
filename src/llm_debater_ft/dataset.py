import os
import json

from config import SYSTEM_PROMPT

from datasets import load_dataset
from convokit import Corpus, download


def create_dataset():
    corpus = Corpus(filename=download("iq2-corpus"))

    iq2_conv_data = []
    for convo in corpus.iter_conversations():
        utts = [
            utt for utt in convo.iter_utterances() if utt.meta["segment"] == 1
        ]  # Discussion only
        if len(utts) < 4:
            continue

        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for utt in utts:
            speakertype = utt.meta["speakertype"]
            content = utt.text.strip()

            if speakertype == "for":
                role = "user"
            elif speakertype == "against":
                role = "assistant"
            elif speakertype == "mod":
                role = "moderator"
            else:
                continue  # Skip audience/etc.

            messages.append({"role": role, "content": content})
        iq2_conv_data.append({"messages": messages})
    # Mix with HiTZ (non-mod pairs as single-turn convos)
    hitz_dataset = load_dataset("HiTZ/counter-argument", split="train")  # From earlier
    hitz_conv_data = []
    for ex in hitz_dataset:
        # Format HiTZ as simple convo (no mod)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": ex["argument"]},
            {"role": "assistant", "content": ex["counter-argument"]},
        ]
        hitz_conv_data.append({"messages": messages})
    # Save mixed
    with open("./data/mixed_debate_convos.jsonl", "w") as f:
        for item in iq2_conv_data:
            f.write(json.dumps(item) + "\n")
        for item in hitz_conv_data:
            f.write(json.dumps(item) + "\n")


def load_data(dataset_path: str = "./data/mixed_debate_convos.jsonl", split="train"):
    if not os.path.isfile(dataset_path):
        create_dataset()
    dataset = load_dataset("json", data_files=dataset_path, split="train")
    dataset = dataset.train_test_split(test_size=0.1)
    return dataset[split]


def main():
    print(load_data())


if __name__ == "__main__":
    main()
