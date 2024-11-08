import re
import json

def process_data(input_text):
    data_entries = []
    current_title = None
    current_conversation = []

    # Split the text into lines and clean them
    lines = [line.strip() for line in input_text.splitlines() if line.strip()]

    i = 0
    while i < len(lines):
        line = lines[i]

        # Check if this is a title (doesn't start with user/ChatGPT)
        if not line.lower().startswith(('user', 'chatgpt')):
            # If we have a previous conversation, save it
            if current_title and current_conversation:
                data_entries.append({
                    "title": current_title,
                    "conversation": current_conversation
                })
                current_conversation = []
            current_title = line
            i += 1
            continue

        # Handle user messages
        if line.lower() == 'user':
            if i + 1 < len(lines):
                content = lines[i + 1]
                current_conversation.append({
                    "role": "user",
                    "content": content
                })
                i += 2  # Skip both the "user" line and the content line
            else:
                i += 1
            continue

        # Handle ChatGPT messages
        if line.lower() == 'chatgpt':
            if i + 1 < len(lines):
                content = lines[i + 1]
                # Remove source annotations
                content = re.sub(r'\[\d+†source\]', '', content).strip()
                current_conversation.append({
                    "role": "assistant",
                    "content": content
                })
                i += 2  # Skip both the "ChatGPT" line and the content line
            else:
                i += 1
            continue

        i += 1

    # Don't forget to add the last conversation
    if current_title and current_conversation:
        data_entries.append({
            "title": current_title,
            "conversation": current_conversation
        })

    return data_entries

def save_to_json(data, filename='processed_chat_data.json'):
    """Save the processed data to a JSON file."""
    with open(filename, 'w', encoding='utf-8') as outfile:
        json.dump(data, indent=2, ensure_ascii=False, fp=outfile)

def main():
    input_text = """
[pasted ChatGPT conversation removed before publishing]
"""
    # Process the data
    processed_data = process_data(input_text)

    # Save to file
    save_to_json(processed_data)

    # Print the result
    print("Final processed data:")
    print(json.dumps(processed_data, indent=2))

if __name__ == "__main__":
    main()