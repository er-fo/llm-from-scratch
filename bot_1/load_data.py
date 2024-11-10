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

    # Print out the first few message pairs to check
    print("First 5 message pairs:")
    for pair in message_pairs[:5]:
        print(f"User: {pair[0]}")
        print(f"Assistant: {pair[1]}")
else:
    print("Key 'conversations' not found in the data.")
