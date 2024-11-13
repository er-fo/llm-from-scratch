from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# Define the path to your saved model
model_path = "C:/Users/erikf/Desktop/Bot_2"

# Load the model and tokenizer
try:
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path)
except Exception as e:
    print(f"Error loading model or tokenizer: {e}")
    exit(1)

# Set pad_token_id to eos_token_id if not defined
if tokenizer.pad_token_id is None:
    tokenizer.pad_token_id = tokenizer.eos_token_id

# Interactive prompt loop
print("Type 'exit' to quit.")
while True:
    prompt = input("You: ")
    if prompt.lower() == "exit":
        break
    
    try:
        # Tokenize input with attention mask
        inputs = tokenizer(prompt, return_tensors="pt", padding=True, truncation=True)
        inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])

        # Generate response with adjusted parameters
        outputs = model.generate(
            inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_length=100,
            num_return_sequences=1,
            pad_token_id=tokenizer.pad_token_id,
            temperature=0.7,          # Controls creativity; higher values = more diverse responses
            top_p=0.9,                # Uses nucleus sampling; considers the top 90% of probable tokens
            top_k=50,                 # Uses top-k sampling; considers the top 50 tokens by probability
            do_sample=True            # Enables sampling-based generation for diverse responses
        )
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)

        print(f"Bot: {response}")
    except Exception as e:
        print(f"Error generating response: {e}")
