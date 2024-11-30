from transformers import PreTrainedTokenizerFast

# Load the tokenizer from the directory
tokenizer = PreTrainedTokenizerFast.from_pretrained("C:\\Users\\erikf\\Desktop\\Bot_7")

# Test encoding and decoding
test_text = "This is a test sentence."
encoded = tokenizer.encode(test_text)
decoded = tokenizer.decode(encoded)

print("Encoded:", encoded)
print("Decoded:", decoded)
