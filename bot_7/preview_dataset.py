from datasets import load_from_disk
import os, random

DATASET_PATH = r"D:\huggingface\datasets\allenai___c4\en\0.0.0\1588ec454efa1a09f29cd18ddd04fe05fc8653a2"

def extract_sample(path, chars=1000):
    dataset = load_from_disk(path)
    random_doc = random.choice(dataset['train'])
    start = random.randint(0, max(0, len(random_doc) - chars))
    sample = random_doc[start:start+chars]

    out_path = r"D:\huggingface\random_sample.txt"
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(sample)

    return f"Saved {chars}-char sample to {out_path}"

print(extract_sample(DATASET_PATH))