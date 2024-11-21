import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel

def load_model_and_tokenizer(model_dir):
    """
    Load the fine-tuned model and tokenizer from the specified directory.
    """
    tokenizer = GPT2Tokenizer.from_pretrained(model_dir)
    model = GPT2LMHeadModel.from_pretrained(model_dir)
    model.eval()  # Set the model to evaluation mode
    return tokenizer, model

def generate_response(prompt, tokenizer, model, max_length=150, temperature=0.7, top_p=0.9):
    """
    Generate a response based on the given prompt.

    Parameters:
    - prompt: The input prompt string.
    - tokenizer: The tokenizer object.
    - model: The fine-tuned model.
    - max_length: Maximum length of the generated response.
    - temperature: Sampling temperature (higher values = more random, lower = more focused).
    - top_p: Nucleus sampling (top-p) for controlling diversity.
    """
    inputs = tokenizer.encode(prompt, return_tensors="pt").to(model.device)
    attention_mask = torch.ones(inputs.shape, device=inputs.device)  # Ensure attention mask is created

    outputs = model.generate(
        inputs,
        attention_mask=attention_mask,  # Pass attention mask
        max_length=max_length,
        temperature=temperature,
        top_p=top_p,
        do_sample=True,  # Enable sampling for temperature and top_p
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return response

def main():
    # Specify the path to your fine-tuned model
    model_dir = "C:\\Users\\erikf\\Desktop\\Bot_6_merge\\Model_1_bittext"

    # Load the fine-tuned model and tokenizer
    tokenizer, model = load_model_and_tokenizer(model_dir)

    # Input prompt for testing
    prompt = "How can I cancel my order?"

    # Generate a response
    response = generate_response(prompt, tokenizer, model)
    print("Response:", response)

if __name__ == "__main__":
    main()
