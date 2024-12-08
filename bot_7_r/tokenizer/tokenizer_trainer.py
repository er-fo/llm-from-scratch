import os
import json
import glob
import time
import shutil
import multiprocessing as mp
import sentencepiece as spm
import torch
import psutil
import re

def extract_text_from_json(json_files, max_files=None):
    """
    Extract text from JSON files assumed to follow the C4 dataset format.
    
    Args:
    - json_files: List of JSON file paths
    - max_files: Limit number of files processed (optional, for testing)
    
    Returns:
    - List of extracted text snippets
    """
    all_text = []
    
    # Limit files if specified
    if max_files:
        json_files = json_files[:max_files]
    
    for file_path in json_files:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                # C4 dataset typically has a 'text' field in each JSON object
                for line in f:
                    try:
                        data = json.loads(line)
                        text = data.get('text', '')
                        if text:
                            all_text.append(text)
                    except json.JSONDecodeError:
                        print(f"Skipping invalid JSON in {file_path}")
        except Exception as e:
            print(f"Error processing {file_path}: {e}")
    
    return all_text

def validate_tokenizer(model_prefix, validation_files):
    """
    Tokenize the validation dataset using the trained SentencePiece model and 
    measure the vocabulary coverage or sentence statistics.
    """
    print("Starting validation...")
    sp = spm.SentencePieceProcessor()
    sp.load(f'{model_prefix}.model')
    
    total_tokens = 0
    total_sentences = 0
    
    for file_path in validation_files:
        try:
            print(f"Processing validation file: {file_path}")
            text_data = extract_text_from_json([file_path])
            
            for sentence in text_data:
                tokens = sp.encode(sentence, out_type=str)
                total_tokens += len(tokens)
                total_sentences += 1
            
        except Exception as e:
            print(f"Error processing {file_path}: {e}")
    
    if total_sentences > 0:
        avg_tokens_per_sentence = total_tokens / total_sentences
        print(f"Validation complete. Average tokens per sentence: {avg_tokens_per_sentence:.2f}")
    else:
        print("No sentences processed during validation.")

def find_latest_checkpoint(checkpoint_dir):
    """
    Find the latest checkpoint in the specified directory with robust number parsing.
    
    Returns:
    - Tuple of (latest_checkpoint_number, processed_files_before_checkpoint)
    - Returns (0, 0) if no checkpoints found
    """
    checkpoints = sorted(glob.glob(os.path.join(checkpoint_dir, 'checkpoint_*.model')), 
                         key=lambda x: int(re.search(r'checkpoint_(\d+)\.model', x).group(1)))
    
    if not checkpoints:
        return 0, 0
    
    latest_checkpoint = checkpoints[-1]
    checkpoint_number = int(re.search(r'checkpoint_(\d+)\.model', latest_checkpoint).group(1))
    
    return checkpoint_number, checkpoint_number

def train_sentencepiece_with_checkpoints(
    dataset_path='D:\\Bot_7_r\\extracted_dataset',
    model_prefix=os.path.join('D:\\Bot_7_r\\extracted_dataset', 'english_ai_tokenizer'),
    vocab_size=128000,
    model_type='unigram',
    checkpoint_interval=25
):
    """
    Train SentencePiece tokenizer incrementally with robust checkpoint resume functionality.
    """
    # Hardware optimization for high-performance systems
    num_cores = mp.cpu_count()
    total_memory = psutil.virtual_memory().total

    # Find all JSON files
    json_files = sorted(glob.glob(os.path.join(dataset_path, 'c4-*.json')))
    print(f"Total files found: {len(json_files)}")
    
    # Define the checkpoint directory
    checkpoint_dir = 'D:\\Bot_7_r\\Trained tokenizer checkpoints'
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Check for existing checkpoints
    latest_checkpoint, processed_files = find_latest_checkpoint(checkpoint_dir)
    
    # Prepare for resume or fresh training
    if latest_checkpoint > 0:
        print(f"Found checkpoint: {latest_checkpoint}. Resuming from file {processed_files}.")
        # Robust checkpoint loading
        try:
            shutil.copy(
                os.path.join(checkpoint_dir, f'checkpoint_{latest_checkpoint}.model'), 
                f'{model_prefix}.model'
            )
            shutil.copy(
                os.path.join(checkpoint_dir, f'checkpoint_{latest_checkpoint}.vocab'), 
                f'{model_prefix}.vocab'
            )
        except FileNotFoundError:
            print(f"Warning: Checkpoint files for {latest_checkpoint} not found. Starting from scratch.")
            latest_checkpoint, processed_files = 0, 0
        
        # Slice json_files to continue from where we left off
        json_files = json_files[processed_files:]
    
    # SentencePiece training arguments
    training_arguments = [
        f'--model_prefix={model_prefix}',
        f'--vocab_size={vocab_size}',
        f'--model_type={model_type}',
        '--character_coverage=1.0',
        '--normalization_rule_name=identity',
        f'--max_sentence_length={16384 if total_memory > 32 * 1024 * 1024 * 1024 else 10000}',
        f'--num_threads={num_cores * 2}'
    ]
    
    total_files = len(json_files)
    start_time = time.time()
    
    for i, file_path in enumerate(json_files):
        print(f"Processing file {i + 1 + processed_files}/{total_files + processed_files}: {file_path}")
        
        try:
            # Extract text from the current file
            text_data = extract_text_from_json([file_path])
            
            # Write the extracted text to a temporary file
            temp_file = os.path.join(dataset_path, 'temp_training_data.txt')
            with open(temp_file, 'w', encoding='utf-8') as outfile:
                outfile.write('\n'.join(text_data))
            
            # Train SentencePiece on this file
            file_start_time = time.time()
            spm.SentencePieceTrainer.train(' '.join([f'--input={temp_file}'] + training_arguments))
            file_end_time = time.time()
            
            # Cleanup temporary file
            os.remove(temp_file)
            
            # Estimate training time
            elapsed_time = file_end_time - file_start_time
            print(f"Time for file {i + 1 + processed_files}: {elapsed_time:.2f} seconds.")
            
            # Save checkpoint every N files
            if ((i + 1) % checkpoint_interval == 0):
                current_checkpoint = i + 1 + processed_files
                checkpoint_model = os.path.join(checkpoint_dir, f'checkpoint_{current_checkpoint}.model')
                checkpoint_vocab = os.path.join(checkpoint_dir, f'checkpoint_{current_checkpoint}.vocab')
                
                shutil.copy(f'{model_prefix}.model', checkpoint_model)
                shutil.copy(f'{model_prefix}.vocab', checkpoint_vocab)
                print(f"Checkpoint saved at file {current_checkpoint}")
        
        except Exception as e:
            print(f"Error processing {file_path}: {e}")
    
    total_elapsed = time.time() - start_time
    print(f"Total training time: {total_elapsed:.2f} seconds.")
    print(f"Tokenizer training completed. Model files: {model_prefix}.model and {model_prefix}.vocab")
    
    # Validation step after training
    validation_files = [
        "D:\\Bot_7_r\\extracted_dataset\\c4-validation.00000-of-00008.json",
        "D:\\Bot_7_r\\extracted_dataset\\c4-validation.00001-of-00008.json",
        "D:\\Bot_7_r\\extracted_dataset\\c4-validation.00002-of-00008.json",
        "D:\\Bot_7_r\\extracted_dataset\\c4-validation.00003-of-00008.json",
        "D:\\Bot_7_r\\extracted_dataset\\c4-validation.00004-of-00008.json",
        "D:\\Bot_7_r\\extracted_dataset\\c4-validation.00005-of-00008.json",
        "D:\\Bot_7_r\\extracted_dataset\\c4-validation.00006-of-00008.json",
        "D:\\Bot_7_r\\extracted_dataset\\c4-validation.00007-of-00008.json"
    ]
    
    # Call the validation function
    validate_tokenizer(model_prefix, validation_files)

if __name__ == '__main__':
    train_sentencepiece_with_checkpoints()