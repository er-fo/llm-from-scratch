import json

# Read and validate the JSON file
with open("C:\\Users\\erikf\\Desktop\\Bot_2_Mistral\\filtered_data.json", 'r', encoding='utf-8') as f:
    data = json.load(f)
    print("First entry:")