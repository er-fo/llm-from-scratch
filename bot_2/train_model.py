from datasets import load_dataset
from transformers import GPT2Tokenizer, GPT2LMHeadModel

# Step 1: Load the text file as a dataset
try:
    dataset = load_dataset('text', data_files={'train': 'training_data.txt'}, split='train')
    print("Step 1: Successfully loaded the dataset.")
except Exception as e:
    print(f"Step 1: Error loading dataset: {e}")

# Step 2: Load the GPT-2 tokenizer
try:
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token  # Use EOS token as pad token
    print("Step 2: Successfully loaded the GPT-2 tokenizer.")
except Exception as e:
    print(f"Step 2: Error loading tokenizer: {e}")

# Step 3: Tokenize the dataset
def tokenize_function(examples):
    return tokenizer(examples["text"], truncation=True, padding="max_length", max_length=512)

try:
    tokenized_datasets = dataset.map(tokenize_function, batched=True)
    print("Step 3: Successfully tokenized the dataset.")
    
    # Preview the tokenized data (only if tokenization is successful)
    print("Preview of the tokenized data:")
    print(tokenized_datasets[:5])  # Display the first 5 tokenized entries
except Exception as e:
    print(f"Step 3: Error tokenizing dataset: {e}")

# Step 4: Load the pre-trained GPT-2 model
try:
    model = GPT2LMHeadModel.from_pretrained("gpt2")
    print("Successfully loaded the pre-trained GPT-2 model.")
except Exception as e:
    print(f"Error loading GPT-2 model: {e}")

# Step 5: Optionally save the tokenized data and model
try:
    tokenized_datasets.save_to_disk("./tokenized_data")
    model.save_pretrained("./pretrained_gpt2")
    print("Successfully saved the tokenized data and the model.")
except Exception as e:
    print(f"Error saving data and model: {e}")
