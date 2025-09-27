from config import ARGUMENTS_DATA_FILE, COUNTER_ARGUMENTS_DATA_FILE, SYSTEM_PROMPT
from datasets import load_dataset, Features, Value
from datasets.combine import concatenate_datasets

def process_dataset(example):

    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": example["argument"]},
            {"role": "assistant", "content": example["counter-argument"]}
        ]
    }
def load_data(split="train"):
    arguments = load_dataset(
        "text", 
        data_files={"train": ARGUMENTS_DATA_FILE}, 
        features=Features({"argument": Value("string")}), 
        split='train')
    counter_arguments = load_dataset(
        "text", 
        data_files={"train": COUNTER_ARGUMENTS_DATA_FILE},
        features=Features({"counter-argument": Value("string")}), 
        split='train')
    dataset = concatenate_datasets([arguments, counter_arguments], axis=1)

    dataset = dataset.map(process_dataset, remove_columns=["argument", "counter-argument"])
    return dataset


def main(): 
    print(load_data())

if __name__ == "__main__":
    main()