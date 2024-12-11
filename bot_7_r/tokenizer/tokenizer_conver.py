from tokenizers import Tokenizer

model_path = r"D:\Bot_7_r\checkpoint_200.model"
output_path = r"D:\Bot_7_r\tokenizer.json"

# Load the tokenizer from the SentencePiece model file
tokenizer = Tokenizer.from_file(model_path)

# Save it as a Hugging Face-compatible JSON file
tokenizer.save(output_path)
print(f"✅ Tokenizer saved to {output_path}")
