import os
import shutil
import torch
import torch.nn as nn
from transformers import PreTrainedModel, PretrainedConfig
from sentencepiece import SentencePieceProcessor
from safetensors.torch import save_file

class CustomDecoderConfig(PretrainedConfig):
    def __init__(self, 
                 vocab_size=128000,       
                 hidden_size=2400,        
                 num_layers=32,           
                 num_heads=48,            
                 intermediate_size=9600,  
                 max_position_embeddings=4096,  
                 dropout_rate=0.1,        
                 **kwargs):
        super().__init__(**kwargs)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.dropout_rate = dropout_rate


class CustomDecoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            embed_dim=config.hidden_size, 
            num_heads=config.num_heads, 
            dropout=config.dropout_rate,
            batch_first=True
        )
        self.layer_norm1 = nn.LayerNorm(config.hidden_size)
        self.dropout1 = nn.Dropout(config.dropout_rate)

        self.fc = nn.Sequential(
            nn.Linear(config.hidden_size, config.intermediate_size),
            nn.GELU(),
            nn.Dropout(config.dropout_rate),
            nn.Linear(config.intermediate_size, config.hidden_size)
        )
        self.layer_norm2 = nn.LayerNorm(config.hidden_size)
        self.dropout2 = nn.Dropout(config.dropout_rate)

    def forward(self, x, attention_mask=None):
        attn_output, _ = self.self_attn(x, x, x, attn_mask=attention_mask)
        x = self.layer_norm1(x + self.dropout1(attn_output))

        fc_output = self.fc(x)
        x = self.layer_norm2(x + self.dropout2(fc_output))
        
        return x


class CustomDecoderModel(PreTrainedModel):
    config_class = CustomDecoderConfig

    def __init__(self, config):
        super().__init__(config)
        self.token_embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.dropout = nn.Dropout(config.dropout_rate)
        
        self.layers = nn.ModuleList([CustomDecoderLayer(config) for _ in range(config.num_layers)])
        self.layer_norm = nn.LayerNorm(config.hidden_size)
        self.output_layer = nn.Linear(config.hidden_size, config.vocab_size)

        self.init_weights()

    def forward(self, input_ids, labels=None, attention_mask=None):
        seq_length = input_ids.size(1)
        position_ids = torch.arange(0, seq_length, dtype=torch.long, device=input_ids.device).unsqueeze(0)

        x = self.token_embeddings(input_ids) + self.position_embeddings(position_ids)
        x = self.dropout(x)

        for layer in self.layers:
            x = layer(x, attention_mask=attention_mask)

        x = self.layer_norm(x)
        logits = self.output_layer(x)
        
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, self.config.vocab_size), labels.view(-1))
            return loss, logits
        
        return logits


def save_model_and_tokenizer(model, tokenizer, output_dir, config):
    os.makedirs(output_dir, exist_ok=True)

    print("Saving model weights...")
    state_dict = model.state_dict()
    safetensors_dict = {k: v.contiguous() for k, v in state_dict.items()}
    save_file(safetensors_dict, os.path.join(output_dir, "model.safetensors"))

    print("Saving model configuration...")
    config.save_pretrained(output_dir)

    print("Saving tokenizer...")
    tokenizer_model_dest = os.path.join(output_dir, "tokenizer.model")
    tokenizer_vocab_dest = os.path.join(output_dir, "tokenizer.vocab")
    
    tokenizer_model_path = r"D:\\Bot_7_r\\checkpoint_200.model"
    tokenizer_vocab_path = r"D:\\Bot_7_r\\checkpoint_200.vocab"

    shutil.copy(tokenizer_model_path, tokenizer_model_dest)
    shutil.copy(tokenizer_vocab_path, tokenizer_vocab_dest)

    print(f"\nModel artifacts saved to: {output_dir}")


def main():
    tokenizer_model_path = r"D:\\Bot_7_r\\checkpoint_200.model"
    output_dir = r"D:\\Bot_7_r\\model_output"

    try:
        print("Initializing Neural Network Configuration...")
        
        config = CustomDecoderConfig(
            vocab_size=128000,       
            hidden_size=2400,        
            num_layers=32,           
            num_heads=48,            
            intermediate_size=9600, 
            max_position_embeddings=4096,  
            dropout_rate=0.1,        
        )
        print("Model Configuration Created Successfully")

        model = CustomDecoderModel(config)
        print("Model Initialized Successfully")

        print("Loading SentencePiece Tokenizer...")
        tokenizer = SentencePieceProcessor(model_file=tokenizer_model_path)
        print("Tokenizer Loaded Successfully")

        save_model_and_tokenizer(model, tokenizer, output_dir, config)

    except Exception as e:
        print(f"An error occurred: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()