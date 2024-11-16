import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration, Trainer, TrainingArguments, DataCollatorForSeq2Seq, EarlyStoppingCallback
import pandas as pd
from datasets import load_dataset
import gc

# Clear GPU memory
def clear_memory():
    torch.cuda.empty_cache()
    gc.collect()

# Tokenize data function
def tokenize_data(entry, tokenizer):
    inputs = tokenizer(
        entry["input"], 
        max_length=512, 
        padding="max_length", 
        truncation=True
    )
    outputs = tokenizer(
        entry["output"], 
        max_length=512, 
        padding="max_length", 
        truncation=True
    )
    return {
        "input_ids": inputs["input_ids"],
        "attention_mask": inputs["attention_mask"],
        "labels": outputs["input_ids"]
    }

# Define CustomDataset
class CustomDataset(torch.utils.data.Dataset):
    def __init__(self, tokenized_data):
        self.tokenized_data = tokenized_data

    def __len__(self):
        return len(self.tokenized_data)

    def __getitem__(self, idx):
        return {
            'input_ids': torch.tensor(self.tokenized_data[idx]['input_ids'], dtype=torch.long),
            'attention_mask': torch.tensor(self.tokenized_data[idx]['attention_mask'], dtype=torch.long),
            'labels': torch.tensor(self.tokenized_data[idx]['labels'], dtype=torch.long),
        }

# Main training function
def main():
    clear_memory()

    # Load training and evaluation datasets
    df = pd.read_csv("C:\\Users\\erikf\\Desktop\\Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv")
    data = [{"input": row["instruction"], "output": row["response"]} for _, row in df.iterrows()]
    eval_dataset = load_dataset("json", data_files="valuation_dataset.json")["train"]

    # Initialize tokenizer and model
    tokenizer = T5Tokenizer.from_pretrained("google/flan-t5-small")
    model = T5ForConditionalGeneration.from_pretrained("google/flan-t5-small")

    # Tokenize data
    tokenized_data = [tokenize_data(entry, tokenizer) for entry in data]
    train_dataset = CustomDataset(tokenized_data)

    # Data collator for seq2seq tasks
    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

    # Training arguments
    training_args = TrainingArguments(
        output_dir="./results",
        eval_strategy="epoch",
        save_strategy="epoch",
        per_device_train_batch_size=6,
        num_train_epochs=5,
        logging_dir="./logs",
        logging_steps=200,
        load_best_model_at_end=True,
        warmup_steps=500,
        gradient_accumulation_steps=8,
        fp16=True,  
        report_to="none",
        dataloader_num_workers=4,
        remove_unused_columns=False,  # Prevents dropping required dataset columns
    )

    # Trainer with early stopping
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    # Train and save the model
    trainer.train()
    model.save_pretrained("./fine_tuned_t5_small")
    tokenizer.save_pretrained("./fine_tuned_t5_small")

    clear_memory()

if __name__ == "__main__":
    main()
