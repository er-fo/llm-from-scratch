import os
import json
import sentencepiece as spm
import random

def extract_text_from_json(json_files, max_texts=1000):
    """Extract text from C4 validation JSON files with memory limit."""
    all_text = []
    for file_path in json_files:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        data = json.loads(line)
                        text = data.get('text', '')
                        if text and len(text) > 10:  # Ignore very short texts
                            all_text.append(text)
                            if len(all_text) >= max_texts:
                                return all_text
                    except json.JSONDecodeError:
                        continue
        except Exception as e:
            print(f"Error processing {file_path}: {e}")
    return all_text

def validate_tokenizer(model_path, validation_files):
    """Memory-efficient tokenizer validation."""
    sp = spm.SentencePieceProcessor(model_file=model_path)
    
    texts = extract_text_from_json(validation_files)
    
    print(f"Tokenizer Validation:")
    print(f"Vocabulary Size: {sp.vocab_size()}")
    print(f"Total texts processed: {len(texts)}")
    
    token_stats = []
    for text in texts:
        tokens = sp.encode(text, out_type=str)
        token_stats.append(len(tokens))
    
    print(f"Average tokens per text: {sum(token_stats)/len(token_stats):.2f}")
    print(f"Min tokens: {min(token_stats)}")
    print(f"Max tokens: {max(token_stats)}")

# Validation file paths
validation_files = [
    r"D:\Bot_7_r\extracted_dataset\c4-validation.00003-of-00008.json",
    r"D:\Bot_7_r\extracted_dataset\c4-validation.00004-of-00008.json",
    r"D:\Bot_7_r\extracted_dataset\c4-validation.00005-of-00008.json",
    r"D:\Bot_7_r\extracted_dataset\c4-validation.00006-of-00008.json",
    r"D:\Bot_7_r\extracted_dataset\c4-validation.00007-of-00008.json",
    r"D:\Bot_7_r\extracted_dataset\c4-validation.00000-of-00008.json",
    r"D:\Bot_7_r\extracted_dataset\c4-validation.00001-of-00008.json",
    r"D:\Bot_7_r\extracted_dataset\c4-validation.00002-of-00008.json"
]

# Model path
model_path = r"D:\Bot_7_r\Trained tokenizer checkpoints\checkpoint_200.model"

# Run validation
validate_tokenizer(model_path, validation_files)