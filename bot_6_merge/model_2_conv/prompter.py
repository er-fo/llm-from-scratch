import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel

def load_model_and_tokenizer(model_path):
    """
    Load the fine-tuned GPT-2 model and tokenizer from the specified path.
    """
    tokenizer = GPT2Tokenizer.from_pretrained(model_path)
    model = GPT2LMHeadModel.from_pretrained(model_path)
    return tokenizer, model

def generate_response(context, tokenizer, model, max_length=200, temperature=0.7, top_p=0.9):
    """
    Generate a response from the model based on the conversation context.
    """
    # Combine context into a single string
    combined_context = " ".join(context)
    
    # Encode the context
    inputs = tokenizer.encode(combined_context, return_tensors="pt")
    
    # Generate the response
    outputs = model.generate(
        inputs,
        max_length=max_length,
        temperature=temperature,
        top_p=top_p,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id
    )
    
    # Decode and return the response
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return response

def main():
    # Specify the path to your fine-tuned model
    model_path = "C:\\Users\\erikf\\Desktop\\Bot_6_merge\\Model_2_Conv"
    
    # Load the model and tokenizer
    tokenizer, model = load_model_and_tokenizer(model_path)
    
    # Set the model to evaluation mode
    model.eval()
    
    # Initialize context history
    context = []
    max_context_length = 5  # Limit context to the last 5 exchanges
    
    print("Chat with your fine-tuned model! Type 'exit' to quit.")
    while True:
        user_input = input("You: ")
        if user_input.lower() == "exit":
            print("Goodbye!")
            break
        
        # Add user input to context
        context.append(f"You: {user_input}")
        
        # Generate a response
        model_response = generate_response(context, tokenizer, model)
        
        # Add model response to context
        context.append(f"Model: {model_response}")
        
        # Maintain context length
        if len(context) > max_context_length * 2:  # 2 messages per exchange (user + model)
            context = context[-max_context_length * 2:]
        
        # Display the response
        print(f"Model: {model_response}\n")

if __name__ == "__main__":
    main()
