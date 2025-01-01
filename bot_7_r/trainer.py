import os

# Set the environment variable for PyTorch CUDA memory management
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:256'

import sys
import glob
import json
import logging
import torch
from tqdm import tqdm
import sentencepiece as spm
import datetime
from safetensors.torch import load_file, save_file
from nn_create import CustomDecoderModel, CustomDecoderConfig  # Ensure both are imported
from torch.amp import GradScaler, autocast  # Update import for GradScaler
import argparse

# Comprehensive paths configuration
PATHS = {
    'model_config': r"D:\Bot_7_r\model_output\config.json",
    'model_weights': r"D:\Bot_7_r\model_output\model.safetensors",
    'tokenizer_model': r"D:\Bot_7_r\model_output\tokenizer.model",
    'dataset_base': r"D:\Bot_7_r\extracted_dataset",
    'preprocessed_dir': r"D:\Bot_7_r\Preprocessed_files",
    'model_checkpoint_dir': r"D:\Bot_7_r\model_checkpoints",
    'train_output_dir': r"D:\Bot_7_r\train_output",
    'logs_dir': r"D:\Bot_7_r\logs"
}

# Ensure all directories exist
for path in PATHS.values():
    if path.endswith(('.json', '.model', '.safetensors')):
        continue
    os.makedirs(path, exist_ok=True)

# Advanced logging configuration
def setup_logging():
    """
    Set up comprehensive logging with file and console handlers.
    """
    # Ensure logs directory exists
    os.makedirs(PATHS['logs_dir'], exist_ok=True)
    
    # Create logger
    logger = logging.getLogger('ai_training')
    logger.setLevel(logging.INFO)
    
    # Clear any existing handlers
    logger.handlers.clear()
    
    # File handler
    file_handler = logging.FileHandler(
        os.path.join(PATHS['logs_dir'], f'training_{datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
    )
    file_handler.setLevel(logging.INFO)
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    
    # Formatter
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    # Add handlers
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger

# Global logger
logger = setup_logging()

def load_model_and_tokenizer():
    try:
        # Define the device
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load configuration manually
        with open(PATHS['model_config'], 'r') as f:
            config_dict = json.load(f)
        
        # Create configuration using custom config class
        config = CustomDecoderConfig(**config_dict)
        
        # Load model using the custom model class
        model = CustomDecoderModel(config).to(device)
        
        # Load weights
        state_dict = load_file(PATHS['model_weights'])
        model.load_state_dict(state_dict)
        
        # Load tokenizer
        tokenizer = spm.SentencePieceProcessor(model_file=PATHS['tokenizer_model'])
        
        return model, tokenizer, device
    
    except Exception as e:
        logger.error(f"Fatal error loading model and tokenizer: {e}")
        raise

def preprocess_file(file_path, tokenizer, max_seq_length=4096):
    """
    Advanced file preprocessing with robust error handling.
    """
    preprocessed_filepath = os.path.join(
        PATHS['preprocessed_dir'], 
        f"preprocessed_{os.path.basename(file_path)}.pt"
    )
    
    # Check cached file
    if os.path.exists(preprocessed_filepath):
        logger.info(f"Using cached preprocessed file: {preprocessed_filepath}")
        return preprocessed_filepath

    token_tensors = []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in tqdm(f, desc=f"Preprocessing {os.path.basename(file_path)}", leave=False):
                try:
                    data = json.loads(line.strip())
                    text = data.get('text', '')
                    
                    # Advanced filtering
                    if text and len(text) > 50:
                        tokens = tokenizer.encode(text, out_type=int)
                        tokens = tokens[:max_seq_length]
                        token_tensor = torch.tensor(tokens, dtype=torch.long)
                        token_tensors.append(token_tensor)
                
                except json.JSONDecodeError:
                    logger.warning(f"Skipping invalid JSON line in {file_path}")
                except Exception as line_error:
                    logger.error(f"Error processing line in {file_path}: {line_error}")
        
        if token_tensors:
            torch.save(token_tensors, preprocessed_filepath)
            logger.info(f"Saved preprocessed data to {preprocessed_filepath}")
            return preprocessed_filepath
        else:
            logger.warning(f"No valid data found in {file_path}")
            return None
    
    except Exception as e:
        logger.error(f"Catastrophic error preprocessing {file_path}: {e}")
        return None

def train_on_preprocessed_files(model, preprocessed_filepaths, device, learning_rate, max_seq_length):
    """
    Advanced training with comprehensive error management.
    """
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)  # Use the learning rate from args
    scaler = GradScaler('cuda')  # Initialize the scaler for mixed precision with the new syntax
    
    total_loss = 0
    total_batches = 0
    accumulation_steps = 4  # Gradient accumulation steps
    
    for filepath in preprocessed_filepaths:
        try:
            # Load preprocessed data with weights_only=True
            data = torch.load(filepath, weights_only=True)  # Set weights_only to True
            
            # Train on each token sequence
            for tokens in data:
                try:
                    tokens = tokens.to(device)
                    
                    # Limit sequence length
                    tokens = tokens[:max_seq_length]  # Ensure tokens do not exceed max_seq_length
                    
                    # Forward pass with mixed precision
                    with autocast(device_type='cuda'):
                        optimizer.zero_grad()
                        loss, logits = model(input_ids=tokens.unsqueeze(0), labels=tokens.unsqueeze(0))
                    
                    # Backward pass
                    scaler.scale(loss).backward()
                    
                    if (total_batches + 1) % accumulation_steps == 0:
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad()
                    
                    total_loss += loss.item()
                    total_batches += 1
                    
                    if total_batches % 10 == 0:
                        logger.info(f"Training progress: Batch {total_batches}, Loss: {loss.item():.4f}")
                
                except RuntimeError as batch_error:
                    logger.error(f"CUDA/Training error in batch: {batch_error}")
                    if 'out of memory' in str(batch_error):
                        logger.warning("Out of memory error. Clearing cache and retrying...")
                        torch.cuda.empty_cache()  # Clear cache
                        continue  # Skip to the next batch
                    else:
                        raise  # Re-raise if it's not an out-of-memory error
        
        except Exception as file_error:
            logger.error(f"Error training on {filepath}: {file_error}")
    
    avg_loss = total_loss / total_batches if total_batches > 0 else 0
    logger.info(f"Training batch completed. Average Loss: {avg_loss:.4f}")
    
    return model

def save_checkpoint(model, epoch, batch_idx):
    """
    Comprehensive checkpoint saving with inference compatibility.
    """
    try:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        checkpoint_base = f'model_checkpoint_epoch{epoch}_batch{batch_idx}_{timestamp}'
        
        # Weights
        weights_path = os.path.join(
            PATHS['model_checkpoint_dir'], 
            f'{checkpoint_base}.safetensors'
        )
        save_file(model.state_dict(), weights_path)
        
        # Configuration
        config_path = os.path.join(
            PATHS['model_checkpoint_dir'], 
            f'{checkpoint_base}_config.json'
        )
        model.config.to_json_file(config_path)
        
        logger.info(f"Checkpoint saved: {weights_path}")
        return weights_path
    
    except Exception as e:
        logger.error(f"Checkpoint saving failed: {e}")
        return None

def find_latest_checkpoint():
    """
    Find the most recent model checkpoint.
    """
    try:
        checkpoints = sorted(
            glob.glob(os.path.join(PATHS['model_checkpoint_dir'], 'model_checkpoint_*_epoch*_batch*.safetensors')),
            key=os.path.getmtime
        )
        return checkpoints[-1] if checkpoints else None
    
    except Exception as e:
        logger.error(f"Error finding latest checkpoint: {e}")
        return None

def main():
    """
    Main entry point with mode selection.
    """
    parser = argparse.ArgumentParser(description="AI Model Training and Inference")
    parser.add_argument('--mode', choices=['train'], default='train',
                        help='Run mode: training only')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Specific checkpoint for inference')
    parser.add_argument('--learning_rate', type=float, default=1e-5,
                        help='Learning rate for the optimizer')
    parser.add_argument('--max_seq_length', type=int, default=4096,
                        help='Maximum sequence length for training to reduce memory usage')

    args = parser.parse_args()

    if args.mode == 'train':
        main_training(args.learning_rate, args.max_seq_length)

def main_training(learning_rate, max_seq_length):
    """
    Comprehensive training pipeline with robust error management.
    """
    try:
        # Load model, tokenizer, and device
        model, tokenizer, device = load_model_and_tokenizer()
        
        # Check for the latest checkpoint
        latest_checkpoint = find_latest_checkpoint()
        if latest_checkpoint:
            logger.info(f"Loading model from checkpoint: {latest_checkpoint}")
            state_dict = load_file(latest_checkpoint)
            model.load_state_dict(state_dict)
        else:
            logger.info("No checkpoint found. Starting training from scratch.")
        
        # Get dataset files
        dataset_files = sorted(glob.glob(os.path.join(PATHS['dataset_base'], 'c4-train.*.json')))
        total_files = len(dataset_files)
        logger.info(f"Total dataset files found: {total_files}")
        
        # Get already preprocessed files
        preprocessed_files = sorted(glob.glob(os.path.join(PATHS['preprocessed_dir'], 'preprocessed_*.pt')))
        total_preprocessed = len(preprocessed_files)
        logger.info(f"Total preprocessed files found: {total_preprocessed}")

        # Determine how many files have been used based on the checkpoint
        checkpoint_batch = 0  # Assuming you want to continue from batch 0
        used_files = checkpoint_batch * 5  # Each checkpoint corresponds to 5 files

        # Filter out already used preprocessed files
        unused_preprocessed_files = preprocessed_files[used_files:total_preprocessed]

        # Training configuration
        max_files_per_batch = 1  # Set batch size to 1
        total_epochs = 3
        
        # Main training loop
        for epoch in range(total_epochs):
            logger.info(f"Starting Epoch {epoch + 1}/{total_epochs}")
            
            # Process files one at a time
            for i in range(0, len(unused_preprocessed_files), max_files_per_batch):
                batch_files = unused_preprocessed_files[i:i + max_files_per_batch]
                
                # Train on preprocessed files
                if batch_files:
                    model = train_on_preprocessed_files(model, batch_files, device, learning_rate, max_seq_length)
                    
                    # Save checkpoint
                    save_checkpoint(model, epoch, i)
        
        logger.info("Training complete!")
    
    except Exception as e:
        logger.error(f"Training failed catastrophically: {e}")
        raise

if __name__ == "__main__":
    main()