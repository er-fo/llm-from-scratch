import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer, Trainer, TrainingArguments
from datasets import load_dataset
from torch.utils.data import Dataset

class CustomDataset(Dataset):
    def __init__(self, dataset, tokenizer, max_length=512):
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __len__(self):
        return len(self.dataset)
        
    def __getitem__(self, idx):
        item = self.dataset[idx]
        input_encoding = self.tokenizer(
            item['instruction'],  # 'instruction' is the input text
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        target_encoding = self.tokenizer(
            item['response'],  # 'response' is the target text
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        return {
            'input_ids': input_encoding['input_ids'].squeeze(),
            'attention_mask': input_encoding['attention_mask'].squeeze(),
            'labels': target_encoding['input_ids'].squeeze()
        }

def train_model():
    model_name = "google/flan-t5-large"
    tokenizer = T5Tokenizer.from_pretrained(model_name)
    model = T5ForConditionalGeneration.from_pretrained(model_name)
    
    # Load dataset and inspect the available splits
    dataset = load_dataset("bitext/Bitext-combined-banking-wealth_management-mortgage_loans")
    
    # Print dataset structure to understand available splits
    print("Dataset structure:", dataset)
    
    # Get the first available split from the dataset
    available_splits = list(dataset.keys())
    if not available_splits:
        raise ValueError("Dataset is empty or not properly loaded")
    
    # Use the first available split
    main_split = available_splits[0]
    print(f"Using split: {main_split}")
    
    # Create train-test split from the available data
    train_data = dataset[main_split].train_test_split(test_size=0.1)  # 90% training, 10% evaluation
    
    # Prepare train and eval datasets
    train_dataset = CustomDataset(train_data['train'], tokenizer)
    eval_dataset = CustomDataset(train_data['test'], tokenizer)
    
    # Define training arguments
    training_args = TrainingArguments(
        output_dir="./flan-t5-finetuned",
        num_train_epochs=3,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        warmup_steps=100,
        weight_decay=0.01,
        logging_dir="./logs",
        logging_steps=100,
        save_steps=500,
        eval_steps=500,
        evaluation_strategy="steps",
        load_best_model_at_end=True,
        save_total_limit=2,
        fp16=True if torch.cuda.is_available() else False,
    )
    
    # Initialize trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
    )
    
    # Start training
    trainer.train()
    
    # Save the fine-tuned model
    model.save_pretrained("./flan-t5-finetuned-final")
    tokenizer.save_pretrained("./flan-t5-finetuned-final")

if __name__ == "__main__":
    train_model()