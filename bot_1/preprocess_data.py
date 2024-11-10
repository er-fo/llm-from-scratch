import json

# Load your JSON file with UTF-8 encoding
with open("final_chatgpt_conversations.json", "r", encoding="utf-8") as file:
    data = json.load(file)

# Extract conversation data
if 'conversations' in data:
    conversations = data['conversations']
    
    # Prepare a list of message pairs (user message and assistant response)
    message_pairs = []
    
    for conversation in conversations:
        messages = conversation['messages']
        user_messages = []
        assistant_messages = []
        
        for message in messages:
            if message['role'] == 'user':
                user_messages.append(message['content'])
            elif message['role'] == 'assistant':
                assistant_messages.append(message['content'])
        
        # Store message pairs in a list
        for user_message, assistant_message in zip(user_messages, assistant_messages):
            message_pairs.append((user_message, assistant_message))

    # Save the preprocessed data as a text file (for model training)
    with open("preprocessed_data.txt", "w", encoding="utf-8") as out_file:
        for pair in message_pairs:
            out_file.write(f"User: {pair[0]}\n")
            out_file.write(f"Assistant: {pair[1]}\n\n")
    
    print("Preprocessed data saved as 'preprocessed_data.txt'.")
else:
    print("Key 'conversations' not found in the data.")
