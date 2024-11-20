import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel, Trainer, TrainingArguments, DataCollatorForLanguageModeling, EarlyStoppingCallback
from datasets import Dataset, load_dataset
import pandas as pd
import gc

# Clear GPU memory
def clear_memory():
    torch.cuda.empty_cache()
    gc.collect()

# Tokenize data function
def tokenize_data(batch, tokenizer):
    return tokenizer(
        batch["text"], 
        max_length=512, 
        truncation=True, 
        padding="max_length", 
        return_tensors="pt"
    )

# Main training function
def main():
    clear_memory()

    # Step 1: Load and prepare the training data
    train_df = pd.read_csv("C:\\Users\\erikf\\Desktop\\Bot_6_merge\\Model_1_bittext\\customer-support-llm-chatbot-training-dataset-main\\customer-support-llm-chatbot-training-dataset-main\\data\\Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv")
    train_data = [{"text": f"<|startoftext|>{row['instruction']} {row['response']}<|endoftext|>"} for _, row in train_df.iterrows()]
    train_dataset = Dataset.from_list(train_data)

    # Step 2: Load evaluation dataset from JSON (updated path)
    eval_dataset = load_dataset("json", data_files="C:\\Users\\erikf\\Desktop\\Bot_6_merge\\Model_1_bittext\\valuation_dataset.json")["train"]
    eval_data = eval_dataset.map(lambda batch: {"text": f"<|startoftext|>{batch['input']} {batch['output']}<|endoftext|>"})
    eval_data = eval_data.remove_columns([col for col in eval_data.column_names if col != "text"])

    # Step 3: Initialize the tokenizer and model
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")  # Using standard GPT-2 model
    tokenizer.add_special_tokens({"pad_token": "<|pad|>", "bos_token": "<|startoftext|>", "eos_token": "<|endoftext|>"})

    model = GPT2LMHeadModel.from_pretrained("gpt2")  # Loading standard GPT-2 model
    model.resize_token_embeddings(len(tokenizer))  # Adjust for added special tokens

    # Step 4: Tokenize datasets
    def preprocess(example):
        return tokenize_data(example, tokenizer)
    
    tokenized_train_dataset = train_dataset.map(preprocess, batched=True, remove_columns=["text"])
    tokenized_eval_dataset = eval_data.map(preprocess, batched=True, remove_columns=["text"])

    # Step 5: Data collator for language modeling tasks
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False  # GPT-2 is not trained with masked language modeling
    )

    # Step 6: Define training arguments
    training_args = TrainingArguments(
        output_dir="C:\\Users\\erikf\\Desktop\\Bot_6_merge\\Model_1_bittext",  # Updated save directory
        overwrite_output_dir=True,
        per_device_train_batch_size=8,
        num_train_epochs=3,
        save_strategy="epoch",
        evaluation_strategy="epoch",
        load_best_model_at_end=True,
        logging_dir="./logs",
        logging_steps=200,
        fp16=True,  # Mixed precision for faster training
        gradient_accumulation_steps=8,
        report_to="none",
        save_total_limit=2,
        dataloader_num_workers=4,
        remove_unused_columns=False,  # Avoid dropping important columns
    )

    # Step 7: Trainer with EarlyStoppingCallback
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train_dataset,
        eval_dataset=tokenized_eval_dataset,
        data_collator=data_collator,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    # Step 8: Train the model
    trainer.train()

    # Step 9: Save the fine-tuned model and tokenizer
    model.save_pretrained("C:\\Users\\erikf\\Desktop\\Bot_6_merge\\Model_1_bittext")  # Updated save directory
    tokenizer.save_pretrained("C:\\Users\\erikf\\Desktop\\Bot_6_merge\\Model_1_bittext")  # Updated save directory

    clear_memory()

if __name__ == "__main__":
    main()
