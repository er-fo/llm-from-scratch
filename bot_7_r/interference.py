import torch
from transformers import PreTrainedTokenizerFast
import sentencepiece as spm
from safetensors.torch import load_file
from nn_create import CustomDecoderModel, CustomDecoderConfig
import json
from typing import Optional, Dict, Any

class CustomLLMInference:
    def __init__(
        self,
        model_path: str,
        tokenizer_model_path: str,
        config_path: Optional[str] = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.device = device
        self.config = self._load_config(config_path)
        self.sp_processor = spm.SentencePieceProcessor(model_file=tokenizer_model_path)
        self.model = self._load_model(model_path)

    def _load_config(self, config_path: str) -> Dict[str, Any]:
        with open(config_path, 'r') as f:
            return json.load(f)

    def _load_model(self, model_path: str) -> CustomDecoderModel:
        try:
            # Load configuration
            config = CustomDecoderConfig(**self.config)

            # Initialize model
            model = CustomDecoderModel(config).to(self.device)

            # Load weights
            state_dict = load_file(model_path)
            model.load_state_dict(state_dict)
            model.eval()
            return model
        except Exception as e:
            print(f"Error loading model: {e}")
            raise

    def autoregressive_generate(self, input_ids, max_length=512):
        generated_ids = input_ids.clone().to(self.device)

        self.model.eval()
        for _ in range(max_length - len(input_ids[0])):
            with torch.no_grad():
                logits = self.model(input_ids=generated_ids)  # Assuming direct tensor output
                next_token_logits = logits[:, -1, :]
                next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
                generated_ids = torch.cat([generated_ids, next_token], dim=-1)

                # Print each token as it is generated
                print(self.sp_processor.decode([next_token.item()]), end="", flush=True)

                # Stop if end-of-sequence token is generated
                if next_token.item() == self.sp_processor.piece_to_id("<eos>"):
                    break

        print()  # Finish the line after generation
        return generated_ids

    def generate(
        self,
        prompt: str,
        max_length: int = 12,
        temperature: float = 0.05,
        top_p: float = 0.2,
        top_k: int = 1,
    ) -> str:
        try:
            input_ids = torch.tensor([self.sp_processor.encode(prompt)]).to(self.device)
            
            generated_ids = self.autoregressive_generate(input_ids, max_length=max_length)
            response = self.sp_processor.decode(generated_ids[0].tolist())
            return response[len(prompt):]
        
        except Exception as e:
            print(f"Error during generation: {e}")
            return ""

def main():
    MODEL_PATH = r"D:\\Bot_7_r\\model_output\\model.safetensors"
    TOKENIZER_PATH = r"D:\\Bot_7_r\\model_output\\tokenizer.model"
    CONFIG_PATH = r"D:\\Bot_7_r\\model_output\\config.json"

    llm = CustomLLMInference(
        model_path=MODEL_PATH,
        tokenizer_model_path=TOKENIZER_PATH,
        config_path=CONFIG_PATH
    )

    print("Model loaded. Type 'quit' to exit.")
    
    while True:
        try:
            user_input = input("\nPrompt: ").strip()
            if user_input.lower() == 'quit':
                break
            if not user_input:
                continue
            print("\nGenerating...")
            response = llm.generate(user_input)
            print(f"\nResponse: {response}")
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    main()
