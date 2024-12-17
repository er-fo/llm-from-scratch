import os
import glob
import json
import logging
import torch
from tqdm import tqdm
import sentencepiece as spm
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime

# Paths configuration
PATHS = {
    'tokenizer_model': r"D:\Bot_7_r\model_output\tokenizer.model",
    'dataset_base': r"D:\Bot_7_r\extracted_dataset",
    'preprocessed_dir': r"D:\Bot_7_r\Preprocessed_files"
}

# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(PATHS['preprocessed_dir'], 'preprocessing_log.txt')),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def load_latest_checkpoint():
    """
    Load the latest checkpoint if available.
    """
    try:
        checkpoint_files = sorted(glob.glob(os.path.join(PATHS['preprocessed_dir'], 'preprocessed_data_*.pt')))
        if checkpoint_files:
            latest_checkpoint = checkpoint_files[-1]
            data = torch.load(latest_checkpoint)
            logger.info(f"Loaded checkpoint from {latest_checkpoint} with {len(data)} sequences.")
            return data, len(data)
        else:
            logger.info("No checkpoint found. Starting preprocessing from scratch.")
            return [], 0
    except Exception as e:
        logger.error(f"Failed to load checkpoint: {e}")
        return [], 0

class JSONLinesDataset(torch.utils.data.Dataset):
    """
    Custom dataset for loading large JSON Lines files with robust preprocessing and cached loading.
    """
    def __init__(self, file_paths, tokenizer, max_seq_length=4096, checkpoint_interval=20):
        self.file_paths = file_paths
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.cached_data, self.processed_files_count = load_latest_checkpoint()
        self.checkpoint_interval = checkpoint_interval
        self._preprocess_data()

    def _preprocess_file(self, file_path):
        """
        Process a single file and return the token tensors.
        """
        token_tensors = []
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in tqdm(f, desc=f"Processing {os.path.basename(file_path)}", leave=False):
                    try:
                        data = json.loads(line.strip())
                        text = data.get('text', '')

                        if text:
                            # Tokenize and truncate
                            tokens = self.tokenizer.encode(text, out_type=int)
                            tokens = tokens[:self.max_seq_length]

                            # Convert to tensor
                            token_tensor = torch.tensor(tokens, dtype=torch.long)
                            token_tensors.append(token_tensor)

                    except json.JSONDecodeError:
                        logger.warning(f"Skipping invalid JSON line in {file_path}")
                    except Exception as line_error:
                        logger.error(f"Error processing line in {file_path}: {line_error}")

        except Exception as file_error:
            logger.error(f"Error processing file {file_path}: {file_error}")

        return token_tensors

    def _save_checkpoint(self):
        """
        Save the current cached data as a checkpoint in smaller batches to avoid OOM errors.
        """
        if self.cached_data:
            try:
                batch_size = 10000  # Save in chunks of 10,000 sequences
                timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                os.makedirs(PATHS['preprocessed_dir'], exist_ok=True)
                
                for i in range(0, len(self.cached_data), batch_size):
                    checkpoint_filepath = os.path.join(
                        PATHS['preprocessed_dir'], 
                        f'preprocessed_data_{timestamp}_part{i // batch_size}.pt'
                    )
                    torch.save(self.cached_data[i:i + batch_size], checkpoint_filepath)
                    logger.info(f"Saved checkpoint batch {i // batch_size} with {len(self.cached_data[i:i + batch_size])} sequences to {checkpoint_filepath}")
                
                self.cached_data = []  # Clear the cache after saving

            except RuntimeError as oom_error:
                logger.error(f"OOM error while saving checkpoint: {oom_error}")
                torch.cuda.empty_cache()

            except Exception as save_error:
                logger.error(f"Failed to save checkpoint: {save_error}")

    def _preprocess_data(self):
        """
        Preprocess the data and save it as checkpoints every N files.
        """
        logger.info(f"Starting preprocessing of {len(self.file_paths)} data files...")
        os.makedirs(PATHS['preprocessed_dir'], exist_ok=True)

        with ThreadPoolExecutor(max_workers=os.cpu_count()) as executor:
            futures = {executor.submit(self._preprocess_file, file_path): file_path for file_path in self.file_paths[self.processed_files_count:]}

            for future in tqdm(as_completed(futures), total=len(self.file_paths) - self.processed_files_count, desc="Preprocessing Files"):
                file_path = futures[future]
                try:
                    result = future.result()
                    self.cached_data.extend(result)
                    self.processed_files_count += 1

                    # Save checkpoint every N files
                    if self.processed_files_count % self.checkpoint_interval == 0:
                        logger.info(f"Checkpoint reached at {self.processed_files_count} files.")
                        self._save_checkpoint()

                except Exception as e:
                    logger.error(f"Error in file {file_path}: {e}")

        # Final checkpoint save after all files are processed
        self._save_checkpoint()
        logger.info(f"Preprocessing completed. Total sequences: {self.processed_files_count}")

def preprocess_data():
    """
    Function to preprocess data files and save the checkpoint.
    """
    try:
        # Load tokenizer
        tokenizer = spm.SentencePieceProcessor(model_file=PATHS['tokenizer_model'])

        # Find all dataset files
        dataset_files = sorted(glob.glob(os.path.join(PATHS['dataset_base'], 'c4-train.*.json')))
        logger.info(f"Total dataset files found: {len(dataset_files)}")

        # Create and preprocess the dataset
        dataset = JSONLinesDataset(dataset_files, tokenizer)
        logger.info("Data preprocessing completed successfully!")

    except Exception as e:
        logger.error(f"Data preprocessing failed: {e}")
        raise

if __name__ == "__main__":
    preprocess_data()
