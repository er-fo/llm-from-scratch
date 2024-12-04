import torch
import torch.nn as nn
import torch.optim as optim
from datasets import load_dataset
from torch.utils.data import DataLoader
import json
import os
from transformers import PreTrainedTokenizerFast

# Paths and configurations
TOKENIZER_PATH = r'C:\Users\erikf\Desktop\Bot_7\tokenizer.json'
MODEL_PATH = r'C:\Users\erikf\Desktop\Bot_7\saved_model.pth'
SAVE_DIRECTORY = r'C:\Users\erikf\Desktop\Bot_7'

# Load tokenizer
tokenizer = PreTrainedTokenizerFast(tokenizer_file=TOKENIZER_PATH)
vocab_size = 52000

class GenerativeChatTransformer(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, num_layers, d_ff, max_seq_length, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.positional_encoding = nn.Parameter(torch.zeros(1, max_seq_length, d_model))
        self.transformer_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=num_heads,
                dim_feedforward=d_ff,
                dropout=dropout,
                batch_first=True
            ) for _ in range(num_layers)
        ])
        self.fc = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        x = self.embedding(x) + self.positional_encoding[:, :x.size(1), :]
        for layer in self.transformer_layers:
            x = layer(x)
        return self.fc(x)

# Initialize model with larger architecture
model = GenerativeChatTransformer(
    vocab_size=vocab_size,
    d_model=1024,
    num_heads=16,
    num_layers=16,
    d_ff=4096,
    max_seq_length=2048,
    dropout=0.2
)

# Change this line:
dataset = load_dataset('c4', 'en', split='train', trust_remote_code=True)

def tokenize_function(examples):
    return tokenizer(
        examples['text'],
        max_length=2048,
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    )

# Prepare dataset
tokenized_dataset = dataset.map(tokenize_function, batched=True)
dataloader = DataLoader(tokenized_dataset, batch_size=32, shuffle=True)

# Training setup
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
model.to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

# Training loop
num_epochs = 4
for epoch in range(num_epochs):
    model.train()
    total_loss = 0
    for batch in dataloader:
        inputs = batch['input_ids'].to(device)
        labels = inputs.clone().detach()
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs.view(-1, vocab_size), labels.view(-1))
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    print(f'Epoch {epoch+1}/{num_epochs}, Average Loss: {total_loss/len(dataloader)}')

# Save trained model
torch.save(model.state_dict(), os.path.join(SAVE_DIRECTORY, 'trained_model2.pth'))