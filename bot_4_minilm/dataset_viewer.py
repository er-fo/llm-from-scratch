from datasets import load_dataset

# Load the dataset and inspect a small portion
dataset = load_dataset("iamplus/Conversational_Data")

# Check the structure of the dataset
print(dataset)
print(dataset['train'][0])  # Print the first entry to inspect its format
