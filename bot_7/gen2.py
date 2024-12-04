import os
import torch
from torch import nn
import torch.nn.functional as F
from transformers import PreTrainedTokenizerFast

# Paths and configurations
BASE_DIR = "C:/Users/erikf/Desktop/Bot_7"
MODEL_PATH = os.path.join(BASE_DIR, "trained_model.pth")
TOKENIZER_PATH = os.path.join(BASE_DIR, "tokenizer.json")

# Model parameters (must match training configuration)
vocab_size = 52000
embedding_dim = 256
hidden_dim = 512
num_heads = 16
num_layers = 16
seq_length = 2048

# Load tokenizer
tokenizer = PreTrainedTokenizerFast(tokenizer_file=TOKENIZER_PATH)
special_tokens = {
    'pad_token': '[PAD]',
    'eos_token': '[EOS]',
    'bos_token': '[BOS]',
    'unk_token': '[UNK]'
}
tokenizer.add_special_tokens(special_tokens)

# Update vocab size after adding special tokens
vocab_size = len(tokenizer)

# Define model architecture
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

# Initialize model and load trained weights
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SimpleTransformer(vocab_size, embedding_dim, hidden_dim, num_heads, num_layers, seq_length).to(device)
model.load_state_dict(torch.load(MODEL_PATH))
model.eval()

def generate_text(prompt, max_length=100, temperature=0.7):
    model.eval()
    with torch.no_grad():
        # Encode prompt
        input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
        
        for _ in range(max_length):
            # Get model predictions
            outputs = model(input_ids)
            next_token_logits = outputs[:, -1, :] / temperature
            next_token_probs = F.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(next_token_probs, num_samples=1)
            
            # Append predicted token
            input_ids = torch.cat([input_ids, next_token], dim=1)
            
            # Stop if EOS token is generated
            if next_token.item() == tokenizer.eos_token_id:
                break
                
        return tokenizer.decode(input_ids[0], skip_special_tokens=True)

def main():
    print("Model is ready for prompting. Type 'exit' to quit.")
    while True:
        prompt = input("\nEnter your prompt: ")
        if prompt.lower() == 'exit':
            break
        generated_text = generate_text(prompt)
        print(f"Generated: {generated_text}")

if __name__ == "__main__":
    main()
