import json

# Load the filtered data
with open('filtered_data.json', 'r', encoding='utf-8') as file:
    data = json.load(file)

# Open a file to write the text data
with open('training_data.txt', 'w', encoding='utf-8') as output_file:
    for conversation, messages in data.items():
        for message in messages:
            if message.get("From") == "erikfornlund" and message.get("Content"):
                # Write each message's content to the file
                output_file.write(message["Content"] + "\n")
