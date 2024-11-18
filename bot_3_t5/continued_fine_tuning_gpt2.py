from transformers import GPT2LMHeadModel, GPT2Tokenizer
from transformers import Trainer, TrainingArguments
from datasets import load_dataset
import pandas as pd
import torch

def prepare_conversation_data():
    # Load the casual conversation dataset
    dataset = load_dataset("flammenai/casual-conversation-DPO")
    
    # Convert to format suitable for training
    training_data = []
    
    # Process the training split
    for item in dataset['train']:
        # Format to match your existing support query format
        text = f"User: {item['prompt']}\nAssistant: {item['chosen']}\n"
        training_data.append({"text": text})
    
    return dataset['train']  # Return the processed dataset

def train_model(model_path, output_dir):
    # Load your existing fine-tuned model
    model = GPT2LMHeadModel.from_pretrained(model_path)
    tokenizer = GPT2Tokenizer.from_pretrained(model_path)
    
    # Set pad token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = model.config.eos_token_id
    
    # Prepare the training data
    dataset = prepare_conversation_data()
    
    def tokenize_function(examples):
        # Combine prompt and chosen response
        texts = [f"User: {prompt}\nAssistant: {chosen}\n" 
                for prompt, chosen in zip(examples['prompt'], examples['chosen'])]
        
        # Tokenize with padding and truncation
        tokenized = tokenizer(
            texts,
            padding='max_length',
            truncation=True,
            max_length=512,
            return_tensors='pt'
        )
        
        # Convert labels to tensor and handle padding
        tokenized["labels"] = tokenized["input_ids"].clone()
        return tokenized
    
    # Tokenize the dataset
    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset.column_names,
        batch_size=8
    )
    
    # Define training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=5,
        per_device_train_batch_size=4,
        save_steps=500,
        save_total_limit=2,
        learning_rate=1e-5,
        warmup_steps=100,
        logging_dir='./logs',
        logging_steps=100,
    )
    
    # Initialize trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        tokenizer=tokenizer,
    )
    
    # Train the model
    trainer.train()
    
    # Save the model
    trainer.save_model()
    tokenizer.save_pretrained(output_dir)

if __name__ == "__main__":
    model_path = "C:\\Users\\erikf\\Desktop\\Bot_3_T5"  # Your current model path
    output_dir = "./conversation_enhanced_model"  # Where to save the new model
    
    try:
        train_model(model_path, output_dir)
    except Exception as e:
        print(f"An error occurred during training: {str(e)}")