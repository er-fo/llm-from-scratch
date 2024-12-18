import os
import sys
import glob
import json
import logging
import datetime

# Third-party libraries
import torch
from tqdm import tqdm
import sentencepiece as spm
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoModelForCausalLM

# Custom modules
from nn_create import CustomDecoderModel, CustomDecoderConfig  # Ensure both are imported

# Comprehensive paths configuration using environment variables
PATHS = {
    'model_config': os.getenv('MODEL_CONFIG', r"D:\\Bot_7_r\\model_output\\config.json"),
    'model_weights': os.getenv('MODEL_WEIGHTS', r"D:\\Bot_7_r\\model_output\\model.safetensors"),
    'tokenizer_model': os.getenv('TOKENIZER_MODEL', r"D:\\Bot_7_r\\model_output\\tokenizer.model"),
    'dataset_base': os.getenv('DATASET_BASE', r"D:\\Bot_7_r\\extracted_dataset"),
    'preprocessed_dir': os.getenv('PREPROCESSED_DIR', r"D:\\Bot_7_r\\Preprocessed_files"),
    'model_checkpoint_dir': os.getenv('MODEL_CHECKPOINT_DIR', r"D:\\Bot_7_r\\model_checkpoints"),
    'train_output_dir': os.getenv('TRAIN_OUTPUT_DIR', r"D:\\Bot_7_r\\train_output"),
    'logs_dir': os.getenv('LOGS_DIR', r"D:\\Bot_7_r\\logs")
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

def train_on_preprocessed_files(model, preprocessed_filepaths, device):
    """
    Advanced training with comprehensive error management.
    """
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    
    total_loss = 0
    total_batches = 0
    
    for filepath in preprocessed_filepaths:
        try:
            # Load preprocessed data
            data = torch.load(filepath)
            
            # Train on each token sequence
            for tokens in data:
                try:
                    tokens = tokens.to(device)
                    
                    # Forward pass
                    optimizer.zero_grad()
                    outputs = model(input_ids=tokens.unsqueeze(0), labels=tokens.unsqueeze(0))
                    loss = outputs.loss
                    
                    # Backward pass
                    loss.backward()
                    optimizer.step()
                    
                    total_loss += loss.item()
                    total_batches += 1
                    
                    if total_batches % 10 == 0:
                        logger.info(f"Training progress: Batch {total_batches}, Loss: {loss.item():.4f}")
                
                except RuntimeError as batch_error:
                    logger.error(f"CUDA/Training error in batch: {batch_error}")
                    if 'out of memory' in str(batch_error):
                        torch.cuda.empty_cache()
        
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
