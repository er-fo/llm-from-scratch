import torch
from transformers import PreTrainedTokenizerFast, PreTrainedModel
from transformers import AutoModelForCausalLM
import sentencepiece as spm
from typing import Optional, Dict, Any
import json

class CustomLLMInference:
    def __init__(
        self,
        model_path: str,
        tokenizer_model_path: str,
        config_path: Optional[str] = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.device = device
        self.config = self._load_config(config_path) if config_path else None
        self.sp_processor = spm.SentencePieceProcessor(model_file=tokenizer_model_path)
        self.model = self._load_model(model_path)
        
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        with open(config_path, 'r') as f:
            return json.load(f)

    def _load_model(self, model_path: str) -> PreTrainedModel:
        try:
            # Updated model loading with strict=False to bypass key mismatches
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                device_map="auto",
                torch_dtype=torch.float16,
                config=self.config
            )
            model.eval()
            return model
        except RuntimeError as e:
            if 'Missing key(s) in state_dict' in str(e):
                print("Warning: Missing keys detected. Attempting to load model with strict=False.")
                model = AutoModelForCausalLM.from_pretrained(
                    model_path,
                    device_map="auto",
                    torch_dtype=torch.float16,
                    config=self.config,
                    strict=False
                )
                model.eval()
                return model
            else:
                print(f"Error loading model: {e}")
                raise

    def generate(
        self,
        prompt: str,
        max_length: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 50,
    ) -> str:
        try:
            input_ids = torch.tensor([self.sp_processor.encode(prompt)]).to(self.device)
            
            with torch.no_grad():
                outputs = self.model.generate(
                    input_ids,
                    max_length=max_length,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                )
            
            response = self.sp_processor.decode(outputs[0].tolist())
            return response[len(prompt):]
        
        except Exception as e:
            print(f"Error during generation: {e}")
            return ""

def main():
    MODEL_PATH = r"D:\\Bot_7_r\\model_checkpoints\\model_checkpoint_epoch0_batch0_20241218_114145.safetensors"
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
