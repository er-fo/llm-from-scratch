import json
import re

# Load the data
with open('chat_history.json', 'r', encoding='utf-8') as file:
    data = json.load(file)

# Function to clean, filter, and remove empty messages and emojis
def clean_and_filter_data(data):
    filtered_data = {}

    # Define a regular expression to match emojis, excluding Å, Ä, and Ö
    emoji_pattern = re.compile(
        r"[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF\U0001F1E0-\U0001F1FF"
        r"\U0001F900-\U0001F9FF\U0001FA70-\U0001FAFF]+", 
        flags=re.UNICODE
    )

    for conversation, messages in data.items():
        filtered_convo = []
        
        for message in messages:
            if message.get("From") == "erikfornlund" and message.get("Content"):
                # Remove emojis from the content
                cleaned_content = emoji_pattern.sub('', message["Content"]).strip()

                # Only add the message if the cleaned content is not empty
                if cleaned_content:
                    filtered_message = {
                        "From": message.get("From"),
                        "Content": cleaned_content,
                        "Created": message.get("Created")
                    }
                    filtered_convo.append(filtered_message)
        
        # Only include conversation if it has valid messages
        if filtered_convo:
            filtered_data[conversation] = filtered_convo
    
    return filtered_data

# Filter the data
filtered_data = clean_and_filter_data(data)

# Save the filtered data to a new JSON file
with open('filtered_data.json', 'w', encoding='utf-8') as outfile:
    json.dump(filtered_data, outfile, ensure_ascii=False, indent=4)

print("Filtered data saved as 'filtered_data.json'")
