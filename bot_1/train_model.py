import json
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
from datasets import Dataset
import torch
import torch.nn.functional as F

# Load the preprocessed data
try:
    with open("final_preprocessed_data.json", "r", encoding="utf-8") as file:
        data = json.load(file)
except FileNotFoundError:
    raise FileNotFoundError("The file 'final_preprocessed_data.json' was not found. Make sure it's in the correct directory.")

# Access conversations under the correct key, with error handling
conversations = data.get("conversations", [])
if not conversations:
    raise ValueError("No conversations found in 'final_preprocessed_data.json'. Ensure that the data format includes a 'conversations' key with content.")

# Check the number of conversations and print a sample
print("Number of conversations:", len(conversations))
if len(conversations) > 0:
    print("Sample conversation:", conversations[0])

# Load the pre-trained model and tokenizer
model_name = "distilgpt2"
try:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token  # Set the padding token if it’s not already defined
except Exception as e:
    raise RuntimeError(f"Failed to load the model or tokenizer. Check if '{model_name}' is available. Error: {e}")

print(f"Model {model_name} loaded successfully.")

# Prepare the data in text sequences for training
def conversation_to_text(conversation):
    """Converts a conversation's messages into a single text string."""
    if not isinstance(conversation, dict) or 'messages' not in conversation:
        raise ValueError("Each conversation must be a dictionary containing a 'messages' key.")
    return "\n".join(
        f"{msg.get('role', 'unknown')}: {msg.get('content', '')}" for msg in conversation['messages']
    )

# Create a list of conversation texts with error handling
try:
    texts = [conversation_to_text(conv) for conv in conversations]
    if not texts:
        raise ValueError("The extracted text list is empty. Ensure your conversations are structured correctly.")
except Exception as e:
    raise ValueError(f"Error processing conversations: {e}")

# Create a dataset from the texts
try:
    dataset = Dataset.from_dict({"text": texts})
except Exception as e:
    raise RuntimeError(f"Failed to create dataset from conversations: {e}")

# Tokenize the dataset
def tokenize_function(examples):
    """Tokenizes the input examples and handles padding/truncation."""
    try:
        return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=512)
    except Exception as e:
        raise ValueError(f"Tokenization failed: {e}")

try:
    tokenized_datasets = dataset.map(tokenize_function, batched=True)
except Exception as e:
    raise RuntimeError(f"Tokenization error: {e}")

# Custom Trainer class with a custom loss function
class CustomTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        # Define your custom loss calculation here
        # Define your custom loss calculation here
        """Calculates the cross-entropy loss for causal language modeling."""
        labels = inputs.get("input_ids").clone()
        if labels is None:
            raise ValueError("input_ids missing in inputs; tokenization may have failed.")
        
        outputs = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
        logits = outputs.get("logits")

        if logits is None:
            raise ValueError("Model output did not contain logits. Check model compatibility.")

        # Shift logits and labels for loss calculation
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()

        # Calculate cross-entropy loss
        loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100)
        return (loss, outputs) if return_outputs else loss

# Set up training arguments
try:
    training_args = TrainingArguments(
        output_dir="./results",
        evaluation_strategy="no",  # Use "steps" or "epoch" for regular evaluation
        learning_rate=2e-5,
        per_device_train_batch_size=2,
        num_train_epochs=3,
        weight_decay=0.01,
        logging_dir="./logs",  # Directory for storing logs
        save_strategy="epoch",
        save_total_limit=2,  # Limit the number of checkpoints
    )
except Exception as e:
    raise RuntimeError(f"Failed to set training arguments: {e}")

# Initialize the Trainer with the custom loss function
try:
    trainer = CustomTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets,
        tokenizer=tokenizer,
    )
except Exception as e:
    raise RuntimeError(f"Trainer initialization failed: {e}")

# Start training with error handling
try:
    trainer.train()
except Exception as e:
    raise RuntimeError(f"Training failed: {e}")

# Save the trained model and tokenizer
model.save_pretrained('./final_trained_model')
tokenizer.save_pretrained('./final_trained_model')

print("Model and tokenizer saved successfully!")

# --- Stage 3: Text Generation (Model Inference) ---
# Load the trained model and tokenizer for inference
model = AutoModelForCausalLM.from_pretrained('./final_trained_model')
tokenizer = AutoTokenizer.from_pretrained('./final_trained_model')

# Define a function for text generation based on a prompt
def generate_text(prompt, max_length=100):
    # Tokenize the prompt text
    inputs = tokenizer(prompt, return_tensors="pt")
    
    # Generate text from the model
    outputs = model.generate(
        inputs['input_ids'],  # input tokens
        max_length=max_length,  # maximum length of generated text
        num_return_sequences=1,  # number of sequences to generate
        no_repeat_ngram_size=2,  # avoid repeating n-grams
        temperature=0.7,  # controls randomness (higher = more random)
        top_p=0.9,  # nucleus sampling for diversity
        top_k=50,  # controls randomness (higher = more diversity)
    )
    
    # Decode the generated tokens into text
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return generated_text

# Example prompt to generate text
prompt = "What investing tips could you give me?"

# Generate and print text
generated_text = generate_text(prompt)
print("Generated Text:", generated_text)
