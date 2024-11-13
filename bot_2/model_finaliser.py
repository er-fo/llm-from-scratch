import json
from transformers import GPT2Tokenizer, GPT2LMHeadModel, Trainer, TrainingArguments
from datasets import Dataset

# Step 1: Load and preprocess the JSON data
with open("filtered_data.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# Flatten the data and filter out empty content
flattened_data = []
for user, messages in data.items():
    for message in messages:
        if message["Content"]:  # Ignore empty messages
            flattened_data.append(message["Content"])

# Print to check the first few messages (optional)
print(flattened_data[:5])

# Step 2: Tokenize the messages with padding and truncation
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

# Set the pad_token to be the same as eos_token
tokenizer.pad_token = tokenizer.eos_token

# Tokenize each message (with padding, truncation, and a max length)
max_length = 512  # Maximum tokens per message (adjust if needed)
tokenized_data = tokenizer(
    flattened_data, 
    padding=True,       # Pad all sequences to the same length
    truncation=True,    # Truncate sequences that exceed max_length
    max_length=max_length,  # Set a max length for sequences
    return_tensors="pt"     # Return as PyTorch tensors
)

# Print tokenized data for verification (optional)
print(tokenized_data["input_ids"][:5])

# Step 3: Add labels by shifting input_ids
# Labels are the same as the input_ids, except shifted one position
labels = tokenized_data["input_ids"].clone()
labels[:, :-1] = tokenized_data["input_ids"][:, 1:].clone()  # Shifted by one position
labels[:, -1] = tokenizer.pad_token_id  # Replace the last token with pad token id

# Step 4: Create a Hugging Face Dataset from the tokenized data
dataset = Dataset.from_dict({
    "input_ids": tokenized_data["input_ids"].tolist(),
    "labels": labels.tolist(),
})

# Step 5: Load GPT-2 model
model = GPT2LMHeadModel.from_pretrained("gpt2")

# Step 6: Set up the training arguments
training_args = TrainingArguments(
    output_dir="./gpt2_finetuned",  # Directory to save the model
    num_train_epochs=3,  # Adjust the number of epochs
    per_device_train_batch_size=4,  # Adjust based on available memory
    gradient_accumulation_steps=8,  # Adjust if needed
    logging_dir="./logs",  # Directory to save logs
    save_steps=500,  # How often to save the model
    logging_steps=100,  # How often to log training progress
)

# Step 7: Set up the Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
)

# Step 8: Start training the model
trainer.train()

# Define the path where you want to save your model
save_directory = "C:\\Users\\erikf\\Desktop\\Bot_2"

# Save the model and tokenizer
model.save_pretrained(save_directory)
tokenizer.save_pretrained(save_directory)

print(f"Model and tokenizer saved in {save_directory}")
