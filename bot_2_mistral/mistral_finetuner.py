from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForLanguageModeling
from datasets import load_dataset
import torch

# Ensure GPU is available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Load the Pre-trained Mistral 7B Model and Tokenizer
model_name = "mistralai/Mistral-7B-v0.3"  # Update if needed to match exact model name on Hugging Face
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name).to(device)

# 2. Load and Prepare Dataset
# Assuming your preprocessed data is in a JSON file
train_dataset = load_dataset("json", data_files="C:\\Users\\erikf\\Desktop\\Bot_2_Mistral\\filtered_data.json")["train"]

# Tokenize the dataset
def tokenize_function(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=512)

tokenized_datasets = train_dataset.map(tokenize_function, batched=True)

# 3. Define Training Arguments
training_args = TrainingArguments(
    output_dir="./mistral_finetune",
    per_device_train_batch_size=2,  # Recommended starting point for 8GB VRAM
    num_train_epochs=3,
    learning_rate=5e-5,
    fp16=True,  # Enables mixed-precision to save memory
    save_steps=500,
    save_total_limit=2,
    logging_dir="./logs",
    logging_steps=100,
    report_to="none"  # Disable remote logging; adjust if you want to log to other services
)

# 4. Create Data Collator
data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

# 5. Initialize Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets,
    data_collator=data_collator
)

# 6. Fine-tune the Model
trainer.train()

# 7. Save the Fine-tuned Model and Tokenizer
model.save_pretrained("./mistral_finetune")
tokenizer.save_pretrained("./mistral_finetune")
