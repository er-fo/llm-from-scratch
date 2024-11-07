import re
import json

def process_data(input_text):
    data_entries = []
    
    # Define regular expressions to capture title, User query, and ChatGPT response
    title_pattern = r"^.+$"  # Matches any title line (adjust based on actual title pattern)
    user_pattern = r"User\n(.+)"
    chatgpt_pattern = r"ChatGPT\n(.+)"
    tool_pattern = r"\nTool\n.*?(?=\nChatGPT|\nUser|\Z)"  # Matches the Tool section and its content

    # Split input into individual entries if they are grouped together; adjust based on actual input
    entries = input_text.split("\n\n")  # Assuming each entry is separated by two newlines

    for entry in entries:
        # Remove any "Tool" section from the entry
        entry = re.sub(tool_pattern, '', entry, flags=re.DOTALL)

        # Extract title
        title_match = re.search(title_pattern, entry, re.MULTILINE)
        title = title_match.group(0).strip() if title_match else "Untitled"

        # Extract user query
        user_match = re.search(user_pattern, entry, re.MULTILINE)
        user_query = user_match.group(1).strip() if user_match else "No user query found"
        
        # Extract ChatGPT response
        chatgpt_match = re.search(chatgpt_pattern, entry, re.MULTILINE | re.DOTALL)
        chatgpt_response = chatgpt_match.group(1).strip() if chatgpt_match else "No response found"

        # Remove source annotations from ChatGPT response if they are unnecessary
        chatgpt_response = re.sub(r"\[\d+†source\]", "", chatgpt_response)

        # Append extracted data to the list
        data_entries.append({
            "title": title,
            "user_query": user_query,
            "chatgpt_response": chatgpt_response
        })

    return data_entries

# Example usage with sample input
input_text = """
[pasted ChatGPT conversation removed before publishing]
"""

# Process the input text
data = process_data(input_text)

# Save the processed data to JSON file
with open('processed_chat_data.json', 'w') as outfile:
    json.dump(data, outfile, indent=2)

# Print data to verify
print(json.dumps(data, indent=2))
