import torch
from transformers import T5ForConditionalGeneration, ByT5Tokenizer, Trainer, TrainingArguments
from datasets import load_dataset, Dataset
import logging
from typing import Tuple, Dict, List, Union
import psutil
import os

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Configuration optimized for RTX 2080 Super (8GB VRAM) and i9-9900
MODEL_CONFIG = {
    "name": "google/byt5-small",
    "max_source_length": 256,  # Reduced for memory efficiency
    "max_target_length": 128,
    "batch_size": 2,  # Reduced batch size for 8GB VRAM
    "gradient_accumulation": 16,  # Increased to compensate for smaller batch size
    "learning_rate": 3e-4,
    "warmup_ratio": 0.1,
    "num_epochs": 3,
    "num_workers": min(4, psutil.cpu_count() - 1)  # Optimize for i9-9900
}

def safe_str(text: Union[str, list, dict, None]) -> str:
    """Safely convert any input to string with better type handling."""
    if text is None:
        return ""
    if isinstance(text, (list, dict)):
        try:
            return str(text)
        except Exception as e:
            logger.warning(f"Error converting complex type to string: {e}")
            return ""
    try:
        return str(text).strip()
    except Exception as e:
        logger.warning(f"Error converting to string: {e}")
        return ""

def process_conversations(dataset) -> Dataset:
    """Process conversations with improved error handling and type checking."""
    input_texts: List[str] = []
    target_texts: List[str] = []
    
    try:
        if not isinstance(dataset.get('messages', []), list):
            raise ValueError("Expected 'messages' to be a list")
            
        for conversation in dataset['messages']:
            if not isinstance(conversation, list):
                logger.warning("Skipping invalid conversation format")
                continue
                
            messages = []
            for msg in conversation:
                if isinstance(msg, dict) and isinstance(msg.get('role'), str) and msg.get('role') in ('user', 'assistant'):
                    messages.append(msg)
            
            for i in range(0, len(messages)-1, 2):
                if (i+1 < len(messages) and 
                    messages[i].get('role') == 'user' and 
                    messages[i+1].get('role') == 'assistant'):
                    
                    user_text = safe_str(messages[i].get('content'))
                    assistant_text = safe_str(messages[i+1].get('content'))
                    
                    if user_text and assistant_text:  # Only add if both are non-empty
                        input_texts.append(user_text)
                        target_texts.append(assistant_text)
        
        if not input_texts or not target_texts:
            raise ValueError("No valid conversation pairs found in dataset")
            
        return Dataset.from_dict({
            'input_text': input_texts,
            'target_text': target_texts
        })
    except Exception as e:
        logger.error(f"Error in processing conversations: {e}")
        raise

def preprocess_data(examples: Dict, tokenizer: ByT5Tokenizer) -> Dict:
    """Preprocess data with improved error handling and type validation."""
    try:
        if not isinstance(examples, dict):
            raise ValueError("Examples must be a dictionary")
            
        input_texts = [safe_str(text) for text in examples.get("input_text", [])]
        target_texts = [safe_str(text) for text in examples.get("target_text", [])]
        
        if not input_texts or not target_texts:
            raise ValueError("No valid texts found for preprocessing")
            
        model_inputs = tokenizer(
            input_texts,
            max_length=MODEL_CONFIG["max_source_length"],
            padding="max_length",
            truncation=True,
            add_special_tokens=True,
            return_tensors="pt"
        )
        
        with tokenizer.as_target_tokenizer():
            labels = tokenizer(
                target_texts,
                max_length=MODEL_CONFIG["max_target_length"],
                padding="max_length",
                truncation=True,
                add_special_tokens=True,
                return_tensors="pt"
            ).input_ids
        
        model_inputs["labels"] = labels
        return model_inputs
    except Exception as e:
        logger.error(f"Error in preprocessing: {e}")
        raise


def load_and_prepare_data() -> Tuple[Dataset, Dataset]:
    """Load and prepare data with validation checks."""
    try:
        dataset = load_dataset("bitext/Bitext-combined-banking-wealth_management-mortgage_loans")
        logger.info(f"Loading dataset splits: {dataset.keys()}")
        
        if 'train_sft' not in dataset or 'test_sft' not in dataset:
            raise KeyError("Required dataset splits not found")
        
        train_data = process_conversations(dataset['train_sft'])
        test_data = process_conversations(dataset['test_sft'])
        
        if len(train_data) == 0 or len(test_data) == 0:
            raise ValueError("Empty datasets after processing")
            
        logger.info(f"Processed {len(train_data)} training samples and {len(test_data)} test samples")
        return train_data, test_data
    except Exception as e:
        logger.error(f"Error in data preparation: {e}")
        raise

def train_model() -> None:
    try:
        # Set memory optimization flags
        torch.backends.cudnn.benchmark = True
        torch.cuda.empty_cache()
        
        # Initialize tokenizer
        logger.info("Initializing tokenizer...")
        tokenizer = ByT5Tokenizer.from_pretrained(
    MODEL_CONFIG["name"],
    model_max_length=MODEL_CONFIG["max_source_length"],
    padding_side="right"
)
        
        # Initialize model with memory optimizations
        logger.info("Loading model...")
        model = T5ForConditionalGeneration.from_pretrained(
            MODEL_CONFIG["name"],
            torch_dtype=torch.float16  # Use FP16 for memory efficiency
        )
        
        logger.info("Loading and preparing data...")
        train_data, eval_data = load_and_prepare_data()
        
        # Calculate steps
        num_training_steps = (
            len(train_data) 
            // (MODEL_CONFIG["batch_size"] * MODEL_CONFIG["gradient_accumulation"]) 
            * MODEL_CONFIG["num_epochs"]
        )
        
        logger.info(f"Setting up training arguments for {num_training_steps} steps...")
        training_args = TrainingArguments(
            output_dir="./byt5-finetuned",
            num_train_epochs=MODEL_CONFIG["num_epochs"],
            per_device_train_batch_size=MODEL_CONFIG["batch_size"],
            per_device_eval_batch_size=MODEL_CONFIG["batch_size"] * 2,  # Larger eval batch size
            gradient_accumulation_steps=MODEL_CONFIG["gradient_accumulation"],
            learning_rate=MODEL_CONFIG["learning_rate"],
            warmup_ratio=MODEL_CONFIG["warmup_ratio"],
            weight_decay=0.01,
            logging_dir="./logs",
            logging_steps=100,
            save_steps=1000,
            eval_steps=500,
            evaluation_strategy="steps",
            load_best_model_at_end=True,
            save_total_limit=2,
            fp16=True,  # Enable FP16 training
            fp16_opt_level="O2",  # Aggressive FP16 optimization
            report_to=["tensorboard"],
            remove_unused_columns=True,
            dataloader_num_workers=MODEL_CONFIG["num_workers"],
            group_by_length=True,
            gradient_checkpointing=True,
            optim="adamw_torch"  # Memory efficient optimizer
        )
        
        logger.info("Tokenizing training data...")
        tokenized_train = train_data.map(
            lambda x: preprocess_data(x, tokenizer),
            batched=True,
            remove_columns=train_data.column_names,
            desc="Tokenizing training data",
            num_proc=MODEL_CONFIG["num_workers"]
        )
        
        logger.info("Tokenizing evaluation data...")
        tokenized_eval = eval_data.map(
            lambda x: preprocess_data(x, tokenizer),
            batched=True,
            remove_columns=eval_data.column_names,
            desc="Tokenizing evaluation data",
            num_proc=MODEL_CONFIG["num_workers"]
        )
        
        logger.info("Initializing trainer...")
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=tokenized_train,
            eval_dataset=tokenized_eval,
            tokenizer=tokenizer
        )
        
        logger.info("Starting training...")
        trainer.train()
        
        logger.info("Saving final model...")
        model.save_pretrained(
            "./byt5-finetuned-final",
            save_config=True,
            safe_serialization=True
        )
        tokenizer.save_pretrained("./byt5-finetuned-final")
        logger.info("Training completed successfully!")
        
    except Exception as e:
        logger.error(f"Error during training: {str(e)}")
        raise

if __name__ == "__main__":
    try:
        logger.info("Starting training process...")
        train_model()
    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        raise