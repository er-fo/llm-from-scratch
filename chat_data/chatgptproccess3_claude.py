import re
import json

def process_data(input_text):
    data_entries = []
    current_title = None
    current_conversation = []
    
    # Split the text into lines and clean them
    lines = [line.strip() for line in input_text.splitlines() if line.strip()]
    
    # First non-empty line that's not 'user' or 'ChatGPT' is the title
    if lines and not lines[0].lower().startswith(('user', 'chatgpt', 'tool')):
        current_title = lines[0]
        lines = lines[1:]  # Remove title from lines to process
    
    i = 0
    while i < len(lines):
        line = lines[i].lower()
        
        # Skip tool sections
        if line == 'tool':
            # Skip until we find the next user or ChatGPT marker
            i += 1
            while i < len(lines) and not lines[i].lower() in ['user', 'chatgpt']:
                i += 1
            continue
        
        # Handle user messages
        if line == 'user':
            if i + 1 < len(lines) and not lines[i + 1].lower() in ['user', 'chatgpt', 'tool']:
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
        if line == 'chatgpt':
            if i + 1 < len(lines) and not lines[i + 1].lower() in ['user', 'chatgpt', 'tool']:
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
    
    # Add the conversation if we have both title and messages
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