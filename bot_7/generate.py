import torch
from transformers import PreTrainedTokenizerFast
from uq_trainer import SimpleTransformer

# Configurations
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer_path = "C:/Users/erikf/Desktop/Bot_7/tokenizer.json"
model_path = "C:/Users/erikf/Desktop/Bot_7/trained_model.pth"

# Load tokenizer first to get correct vocab size
tokenizer = PreTrainedTokenizerFast(tokenizer_file=tokenizer_path)
# Add special tokens
special_tokens = {
    'pad_token': '[PAD]',
    'eos_token': '[EOS]',
    'bos_token': '[BOS]',
    'unk_token': '[UNK]'
}
tokenizer.add_special_tokens(special_tokens)

# Model parameters (must match training parameters)
vocab_size = len(tokenizer)  # This will be 52004
embedding_dim = 256
hidden_dim = 512
num_heads = 8
num_layers = 6
seq_length = 128

def generate_text(prompt, max_length=50):
    # Initialize model and load weights
    model = SimpleTransformer(vocab_size, embedding_dim, hidden_dim, num_heads, num_layers, seq_length).to(device)
    model.load_state_dict(torch.load(model_path))
    model.eval()

    # Encode prompt
    input_ids = tokenizer.encode(prompt, return_tensors='pt').to(device)
    
    with torch.no_grad():
        for _ in range(max_length):
            outputs = model(input_ids)
            next_token_logits = outputs[:, -1, :]
            next_token = torch.argmax(next_token_logits, dim=-1)
            input_ids = torch.cat([input_ids, next_token.unsqueeze(0)], dim=1)
            if next_token.item() == tokenizer.eos_token_id:
                break
    
    generated_text = tokenizer.decode(input_ids[0], skip_special_tokens=True)
    return generated_text

# Example usage
if __name__ == "__main__":
    while True:
        prompt = input("\nEnter your prompt (or 'quit' to exit): ")
        if prompt.lower() == 'quit':
            break
            
        print("\nGenerating response...")
        response = generate_text(prompt)
        print(f"\nResponse: {response}")