import re
import json

def is_title_line(line):
    """Check if a line is a title (not starting with user/chatgpt/tool and not empty)"""
    if not line:
        return False
    return not any(line.lower().startswith(marker) for marker in ('user', 'chatgpt', 'tool'))

def process_data(input_text):
    data_entries = []
    current_title = None
    current_conversation = []

    # Split by double newlines to separate potential conversations
    conversations = input_text.strip().split('\n\n')
    print(f"Found {len(conversations)} potential conversation blocks")

    for conv_block in conversations:
        if not conv_block.strip():
            continue

        # Split into lines
        lines = [line.strip() for line in conv_block.splitlines() if line.strip()]
        if not lines:
            continue

        print("\nProcessing block:")
        print(lines[0][:50], "...")  # Print first line of block

        # Check if first line is a title
        if is_title_line(lines[0]):
            # If we have a previous conversation, save it
            if current_title and current_conversation:
                print(f"Saving previous conversation with title: {current_title}")
                data_entries.append({
                    "title": current_title,
                    "conversation": current_conversation.copy()
                })
                current_conversation = []

            current_title = lines[0]
            print(f"New title found: {current_title}")
            lines = lines[1:]  # Remove title line

        i = 0
        while i < len(lines):
            line = lines[i].lower()

            # Skip tool sections
            if line == 'tool':
                print("Skipping tool section")
                i += 1
                while i < len(lines) and not lines[i].lower() in ['user', 'chatgpt']:
                    i += 1
                continue

            # Handle user messages
            if line == 'user':
                if i + 1 < len(lines) and not lines[i + 1].lower() in ['user', 'chatgpt', 'tool']:
                    content = lines[i + 1]
                    print(f"Found user message: {content[:50]}...")
                    current_conversation.append({
                        "role": "user",
                        "content": content
                    })
                    i += 2  # Move to the next line after the user message
                else:
                    i += 1
                continue

            # Handle ChatGPT messages
            if line == 'chatgpt':
                if i + 1 < len(lines) and not lines[i + 1].lower() in ['user', 'chatgpt', 'tool']:
                    content = lines[i + 1]
                    content = re.sub(r'\[\d+†source\]', '', content).strip()
                    print(f"Found ChatGPT message: {content[:50]}...")
                    current_conversation.append({
                        "role": "assistant",
                        "content": content
                    })
                    i += 2  # Move to the next line after the ChatGPT message
                else:
                    i += 1
                continue

            i += 1

    # Add the last conversation if we have one
    if current_title and current_conversation:
        print(f"Saving final conversation with title: {current_title}")
        data_entries.append({
            "title": current_title,
            "conversation": current_conversation
        })

    return data_entries

def save_to_json(data, filename='processed_chat_data.json'):
    """Save the processed data to a JSON file."""
    with open(filename, 'w', encoding='utf-8') as outfile:
        json.dump(data, indent=2, ensure_ascii=False, fp=outfile)
    print(f"\nSaved {len(data)} conversations to {filename}")

def main():
    input_text = """
[pasted ChatGPT conversation removed before publishing]
"""
    # Process the data
    processed_data = process_data(input_text)

    # Print detailed output
    print("\nProcessed conversations:")
    for idx, entry in enumerate(processed_data, 1):
        print(f"\nConversation {idx}:")
        print(f"Title: {entry['title']}")
        print(f"Messages: {len(entry['conversation'])}")
        for msg in entry['conversation']:  # Print all messages
            print(f"- {msg['role']}: {msg['content'][:50]}...")

    # Save to file
    save_to_json(processed_data)

if __name__ == "__main__":
    main()