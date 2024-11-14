import torch
from torch.cuda.amp import autocast, GradScaler
from transformers import AutoModelForCausalLM, AutoTokenizer, AdamW
from datasets import load_dataset
from torch.utils.data import DataLoader

## Configuration
model_name = "mistralai/Mistral-7B-v0.3"
batch_size = 1
num_epochs = 3
learning_rate = 1e-5
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load local JSON file correctly
dataset = load_dataset("json", data_files={"train": "C:\\Users\\erikf\\Desktop\\Bot_2_Mistral\\filtered_data.json"})
# For testing, you can use a simple dataset like:
# dataset = load_dataset("wikitext", "wikitext-2-raw-v1")

# Load model with 8-bit quantization and CPU offloading
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    load_in_8bit=True,
    device_map="auto",
    torch_dtype=torch.float16,
    llm_int8_enable_fp32_cpu_offload=True,  # Enable CPU offloading
    llm_int8_threshold=6.0,  # Adjust threshold for int8 quantization
    offload_folder="offload"  # Specify folder for offloading
)
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Reduce sequence length in tokenization
def tokenize_function(examples):
    return tokenizer(examples['input'], padding="max_length", truncation=True, max_length=128)  # Reduced from 256

train_dataset = dataset['train'].map(tokenize_function, batched=True)

# DataLoader
train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

# Optimizer and scaler for mixed precision
optimizer = AdamW(model.parameters(), lr=learning_rate)
with torch.amp.autocast('cuda'):
    outputs = model(inputs, labels=labels)
    loss = outputs.loss

# Training loop
for epoch in range(num_epochs):
    model.train()
    for batch in train_dataloader:
        inputs = batch['input_ids'].to(device)
        labels = batch['labels'].to(device)

        optimizer.zero_grad()

        with autocast():
            outputs = model(inputs, labels=labels)
            loss = outputs.loss

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

    print(f"Epoch {epoch + 1} complete!")

# Save the fine-tuned model and tokenizer
model.save_pretrained("./fine_tuned_model")
tokenizer.save_pretrained("./fine_tuned_model")

print("Training complete! Model saved.")
