import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel

def load_model_and_tokenizer(model_path):
    tokenizer = GPT2Tokenizer.from_pretrained(model_path)
    model = GPT2LMHeadModel.from_pretrained(model_path)
    model.eval()
    return model, tokenizer

def build_prompt(history):
    prompt = ""
    for message in history:
        if message["role"] == "user":
            prompt += f"User: {message['content']}\n"
        elif message["role"] == "assistant":
            prompt += f"Assistant: {message['content']}\n"
    return prompt

def generate_response(model, tokenizer, prompt, max_new_tokens=200, temperature=0.6, top_k=50, top_p=0.95, do_sample=True):
    # Check if prompt is empty
    if not prompt.strip():
        return "Empty prompt received."
    
    try:
        inputs = tokenizer.encode(prompt, return_tensors="pt").to(model.device)
        
        # Check if inputs are empty
        if inputs.size(1) == 0:
            return "Unable to encode prompt."
            
        outputs = model.generate(
            inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            do_sample=do_sample,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            bos_token_id=tokenizer.bos_token_id,
        )
        
        # Extract only the generated text (excluding the input prompt)
        generated_text = tokenizer.decode(outputs[0][inputs.size(1):], skip_special_tokens=True)
        return generated_text
        
    except Exception as e:
        return f"Error generating response: {str(e)}"

def main():
    try:
        model_path = "C:\\Users\\erikf\\Desktop\\Bot_3_T5"
        model, tokenizer = load_model_and_tokenizer(model_path)

        conversation_history = []
        print("Model loaded. Start interacting!")

        while True:
            user_message = input("\nYou: ")
            if user_message.lower() in ["exit", "quit"]:
                print("Goodbye!")
                break

            conversation_history.append({"role": "user", "content": user_message})
            prompt = build_prompt(conversation_history) + "Assistant: "
            response = generate_response(model, tokenizer, prompt)
            print(f"Bot: {response}")
            conversation_history.append({"role": "assistant", "content": response})

    except Exception as e:
        print(f"An error occurred: {str(e)}")

if __name__ == "__main__":
    main()