import re
import json

def process_data(input_text):
    data_entries = []
    # Split into conversation blocks, handling empty lines better
    entries = [entry.strip() for entry in input_text.strip().split('\n\n') if entry.strip()]
    
    current_title = None
    current_conversation = []
    
    for entry in entries:
        # Check if this is a title (doesn't start with 'user' or 'ChatGPT')
        if not re.match(r'^(user|ChatGPT)', entry.lower().strip()):
            # If we have a previous conversation, save it
            if current_title and current_conversation:
                data_entries.append({
                    "title": current_title,
                    "conversation": current_conversation
                })
                current_conversation = []
            current_title = entry.strip()
            continue
        
        # Split entry into lines
        lines = entry.strip().split('\n')
        
        # Process user messages
        if lines[0].lower().startswith('user'):
            user_text = ' '.join(lines[1:]) if len(lines) > 1 else ''
            current_conversation.append({
                "role": "user",
                "content": user_text.strip()
            })
            
        # Process ChatGPT messages
        elif lines[0].lower().startswith('chatgpt'):
            chatgpt_text = ' '.join(lines[1:]) if len(lines) > 1 else ''
            # Remove source annotations
            chatgpt_text = re.sub(r'\[\d+†source\]', '', chatgpt_text)
            current_conversation.append({
                "role": "assistant",
                "content": chatgpt_text.strip()
            })
    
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
    # Example usage
    input_text = """
[pasted ChatGPT conversation removed before publishing]
"""
    # Process the data
    processed_data = process_data(input_text)
    
    # Save to file
    save_to_json(processed_data)
    
    # Print the result
    print(json.dumps(processed_data, indent=2))

if __name__ == "__main__":
    main()
