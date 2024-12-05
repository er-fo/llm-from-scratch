import os

# Set cache directory to D: drive BEFORE other imports
os.environ['HF_HOME'] = "D:/huggingface"
os.environ['HF_DATASETS_CACHE'] = "D:/huggingface/datasets"
os.makedirs("D:/huggingface/datasets", exist_ok=True)

import torch
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset
from transformers import PreTrainedTokenizerFast
from tqdm import tqdm
import json
import pickle
from datasets import load_dataset

# Configurations
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Paths
BASE_DIR = "D:/Bot_7"
tokenizer_path = os.path.join(BASE_DIR, "tokenizer.json")
save_dir = BASE_DIR
os.makedirs(save_dir, exist_ok=True)

# Add dataset checkpoint path
DATASET_CHECKPOINT = os.path.join("D:/huggingface", "dataset_checkpoint.pkl")

# Model Configurations
vocab_size = 52000
embedding_dim = 512
hidden_dim = 1024
num_heads = 64
num_layers = 36
seq_length = 2048
batch_size = 1
epochs = 17
learning_rate = 1e-4

# Load Tokenizer
print("Loading tokenizer...")
tokenizer = PreTrainedTokenizerFast(tokenizer_file=tokenizer_path)

# Add special tokens and resize vocab
special_tokens = {
    'pad_token': '[PAD]',
    'eos_token': '[EOS]',
    'bos_token': '[BOS]',
    'unk_token': '[UNK]'
}
tokenizer.add_special_tokens(special_tokens)

# Explicitly set pad_token
tokenizer.pad_token = '[PAD]'
tokenizer.pad_token_id = tokenizer.convert_tokens_to_ids('[PAD]')

# Update vocab size after adding special tokens
vocab_size = len(tokenizer)
print(f"Tokenizer loaded successfully with vocab size: {vocab_size}")

# Dataset Preparation
class TextDataset(Dataset):
    def __init__(self, tokenizer, seq_length):
        self.tokenizer = tokenizer
        self.seq_length = seq_length
        
        if os.path.exists(DATASET_CHECKPOINT):
            print("Loading dataset from checkpoint...")
            with open(DATASET_CHECKPOINT, 'rb') as f:
                self.data = pickle.load(f)
        else:
            print("No checkpoint found. Loading and processing C4 dataset...")
            # Load a larger portion of the dataset
            dataset = load_dataset('allenai/c4', 'en', split='train', trust_remote_code=True)
            # Take a larger subset if full dataset is too large
            self.data = [item['text'] for item in dataset if len(item['text']) > 100]  # Filter very short texts
            print("Saving dataset checkpoint...")
            with open(DATASET_CHECKPOINT, 'wb') as f:
                pickle.dump(self.data, f)

    def __getitem__(self, idx):
        text = self.data[idx]
        # Add BOS and EOS tokens
        text = f"[BOS] {text} [EOS]"
        tokens = self.tokenizer(
            text,
            max_length=self.seq_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )["input_ids"].squeeze(0)
        
        # Create input and target sequences for next token prediction
        input_ids = tokens[:-1]
        target_ids = tokens[1:]
        
        return input_ids, target_ids

    def __len__(self):
        return len(self.data)

# Define Model
class SimpleTransformer(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_heads, num_layers, seq_length):
        super(SimpleTransformer, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.positional_encoding = nn.Parameter(torch.zeros(1, seq_length, embedding_dim))
        self.transformer_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=embedding_dim,
                nhead=num_heads,
                dim_feedforward=hidden_dim,
                batch_first=True
            ) for _ in range(num_layers)
        ])
        self.fc = nn.Linear(embedding_dim, vocab_size)

    def forward(self, x):
        x = self.embedding(x) + self.positional_encoding[:, :x.size(1), :]
        for layer in self.transformer_layers:
            x = layer(x)
        logits = self.fc(x)
        return logits

# Initialize Model
print("Initializing model...")
model = SimpleTransformer(vocab_size, embedding_dim, hidden_dim, num_heads, num_layers, seq_length).to(device)
print("Model initialized successfully!")

# Load Dataset
dataset = TextDataset(tokenizer, seq_length)
data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

# Checkpoint Resuming Logic
checkpoint_files = sorted(
    [f for f in os.listdir(save_dir) if f.startswith('checkpoint-v2-epoch_') and f.endswith('.pth')],
    key=lambda x: int(x.split('_')[-1].split('.')[0])
)

# Initialize training parameters
start_epoch = 0
best_loss = float('inf')

# Optimizer and Scheduler Setup
optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)

# Resume from last checkpoint if available
if checkpoint_files:
    latest_checkpoint = os.path.join(save_dir, checkpoint_files[-1])
    print(f"Loading checkpoint from {latest_checkpoint}")
    checkpoint = torch.load(latest_checkpoint)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    start_epoch = checkpoint['epoch']
    best_loss = checkpoint.get('best_loss', float('inf'))
    
    print(f"Resuming training from epoch {start_epoch + 1}")
    print(f"Previous best loss: {best_loss:.4f}")

# Training Loop
print("Starting training...")
for epoch in range(start_epoch, epochs):
    model.train()
    total_loss = 0
    progress_bar = tqdm(data_loader, desc=f"Epoch {epoch+1}/{epochs}")
    
    for batch_input, batch_target in progress_bar:
        batch_input, batch_target = batch_input.to(device), batch_target.to(device)
        
        optimizer.zero_grad()
        logits = model(batch_input)
        
        # Reshape logits and targets for loss calculation
        loss = criterion(logits.view(-1, vocab_size), batch_target.view(-1))
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        total_loss += loss.item()
        
        # Update progress bar
        current_lr = optimizer.param_groups[0]['lr']
        progress_bar.set_postfix({
            "Loss": total_loss / (progress_bar.n + 1),
            "LR": f"{current_lr:.2e}"
        })
    
    avg_loss = total_loss / len(data_loader)
    print(f"Epoch {epoch+1} completed with loss: {avg_loss:.4f}")
    
    # Save best model
    if avg_loss < best_loss:
        best_loss = avg_loss
        torch.save(model.state_dict(), os.path.join(save_dir, "best_model.pth"))
    
    # Save checkpoint every epoch with checkpoint-v2 naming
    try:
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': avg_loss,
            'best_loss': best_loss,
        }, os.path.join(save_dir, f"checkpoint-v2-epoch_{epoch+1}.pth"))
    except Exception as e:
        print(f"Error saving checkpoint: {e}")
    
    scheduler.step()

print(f"Training completed! Best loss: {best_loss:.4f}")

# Save Final Model
model_save_path = os.path.join(save_dir, "trained_model.pth")
torch.save(model.state_dict(), model_save_path)
print(f"Model saved to {model_save_path}")