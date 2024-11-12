from transformers import AutoModelForCausalLM, AutoTokenizer

# Load your trained model and tokenizer
model = AutoModelForCausalLM.from_pretrained("./final_trained_model")
tokenizer = AutoTokenizer.from_pretrained("./final_trained_model")

# Ensure pad_token_id is set to eos_token (this fixes the warning)
tokenizer.pad_token = tokenizer.eos_token

# Function to generate a response to a prompt
def generate_response(prompt):
    # Tokenize the prompt and set attention mask
    inputs = tokenizer(prompt, return_tensors="pt", padding=True, truncation=True)
    attention_mask = inputs['attention_mask']

    # Generate the response with sampling enabled
    outputs = model.generate(
        input_ids=inputs['input_ids'], 
        attention_mask=attention_mask,  # Pass the attention_mask
        max_length=100,  # Limit the length of the output
        num_return_sequences=1,  # Generate a single response
        do_sample=True,  # Enable sampling for randomness
        no_repeat_ngram_size=2,  # Avoid repeating n-grams
        top_p=0.95,  # Use top-p sampling
        temperature=0.7,  # Adjust creativity of responses
        pad_token_id=tokenizer.pad_token_id  # Explicitly set pad_token_id
    )

    # Decode the generated output
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return generated_text

# Get user input for the prompt
prompt = input("Enter your prompt: ")

# Generate and print the response
response = generate_response(prompt)
print("Generated Response:")
print(response)
