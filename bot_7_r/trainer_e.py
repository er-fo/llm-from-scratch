import os, sys, glob, json, logging, torch
from tqdm import tqdm
import sentencepiece as spm
from safetensors.torch import load_file, save_file
from nn_create import CustomDecoderModel, CustomDecoderConfig
from torch.amp import GradScaler, autocast
import argparse
from torch.utils.data import Dataset, DataLoader
from datetime import datetime

def load_model_and_tokenizer():
    print("Loading model and tokenizer...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load config
    config_path = r"D:\Bot_7_r\model_output\config.json"
    print(f"Loading config from {config_path}")
    with open(config_path, 'r') as f:
        config_dict = json.load(f)
    config = CustomDecoderConfig(**config_dict)
    
    # Load model
    print("Initializing model...")
    model = CustomDecoderModel(config).to(device)
    print("Loading model weights...")
    state_dict = load_file(r"D:\Bot_7_r\model_output\model.safetensors")
    model.load_state_dict(state_dict)
    
    # Load tokenizer
    print("Loading tokenizer...")
    tokenizer = spm.SentencePieceProcessor(model_file=r"D:\Bot_7_r\model_output\tokenizer.model")
    
    print("Model and tokenizer ready!")
    return model, tokenizer

class StreamingDataset(Dataset):
    def __init__(self, file_paths, tokenizer, max_length=4096):
        print(f"Initializing dataset with {len(file_paths)} files")
        self.file_paths = sorted(file_paths)
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.file_paths)
    
    def __getitem__(self, idx):
        with open(self.file_paths[idx], 'r', encoding='utf-8') as f:
            data = json.loads(f.readline().strip())
            text = data.get('text', '')
            tokens = self.tokenizer.encode(text, out_type=int)[:self.max_length]
            return torch.tensor(tokens, dtype=torch.long)

def save_checkpoint(model, epoch, file_count, checkpoint_dir):
    print("\nSaving checkpoint...")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    checkpoint_path = os.path.join(
        checkpoint_dir,
        f'model_checkpoint_epoch{epoch}_files{file_count}_{timestamp}.safetensors'
    )
    save_file(model.state_dict(), checkpoint_path)
    return checkpoint_path

def train_model(model, train_loader, device, learning_rate, checkpoint_dir, epochs=3, grad_accum_steps=8):
    print(f"\nStarting training with learning rate: {learning_rate}")
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    scaler = GradScaler()
    
    for epoch in range(epochs):
        print(f"\nEpoch {epoch+1}/{epochs}")
        files_processed = 0
        epoch_loss = 0
        
        progress_bar = tqdm(train_loader, desc=f"Training epoch {epoch+1}")
        for batch_idx, batch in enumerate(progress_bar):
            try:
                batch = batch.to(device)
                
                with autocast(device_type='cuda', dtype=torch.float16):
                    loss, _ = model(input_ids=batch, labels=batch)
                    scaled_loss = loss / grad_accum_steps
                
                scaler.scale(scaled_loss).backward()
                
                if (batch_idx + 1) % grad_accum_steps == 0:
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                
                epoch_loss += loss.item()
                files_processed += 1
                
                # Update progress bar
                progress_bar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'avg_loss': f'{epoch_loss/files_processed:.4f}'
                })
                
                if files_processed % 5 == 0:
                    checkpoint_path = save_checkpoint(model, epoch+1, files_processed, checkpoint_dir)
                    print(f"\nCheckpoint saved: {checkpoint_path}")
                
            except RuntimeError as e:
                if 'out of memory' in str(e):
                    print("\nOOM error, clearing cache and continuing...")
                    torch.cuda.empty_cache()
                    continue
                raise e

def main():
    print("Initializing training...")
    parser = argparse.ArgumentParser()
    # Memory-related arguments
    parser.add_argument('--learning_rate', type=float, default=1e-5)
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--grad_accum_steps', type=int, default=32)  # Increased from 8
    parser.add_argument('--max_length', type=int, default=4096)  # Reduced from 4096
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--checkpoint_dir', default=r"D:\Bot_7_r\model_checkpoints")
    args = parser.parse_args()

    print("\nClearing CUDA cache...")
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    
    model, tokenizer = load_model_and_tokenizer()
    model.to(device)
    
    print("\nPreparing dataset...")
    dataset = StreamingDataset(
        glob.glob(r'D:\Bot_7_r\extracted_dataset\*.json'), 
        tokenizer
    )
    train_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    
    print("\nStarting training process...")
    train_model(model, train_loader, device, args.learning_rate, args.checkpoint_dir, args.epochs, args.grad_accum_steps)
    print("\nTraining completed!")

if __name__ == "__main__":
    main()