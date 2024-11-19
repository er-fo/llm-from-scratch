from transformers import AutoModelForQuestionAnswering, AutoTokenizer
from datasets import load_dataset
import torch
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import numpy as np
from datetime import datetime
from typing import List, Dict, Tuple

class ConversationHistory:
    def __init__(self, max_history: int = 5):
        self.history: List[Dict] = []
        self.max_history = max_history
    
    def add_interaction(self, user_message: str, bot_response: str):
        self.history.append({
            'timestamp': datetime.now(),
            'user': user_message,
            'bot': bot_response
        })
        # Keep only the most recent conversations
        if len(self.history) > self.max_history:
            self.history.pop(0)
    
    def get_context_string(self) -> str:
        context = ""
        for interaction in self.history:
            context += f"User: {interaction['user']}\nBot: {interaction['bot']}\n"
        return context.strip()
    
    def clear(self):
        self.history = []

class CustomerSupport:
    def __init__(self, model_path: str):
        # Load models and tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_path)
        self.sentence_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        
        # Load dataset
        print("Loading dataset...")
        dataset = load_dataset("bitext/Bitext-customer-support-llm-chatbot-training-dataset")
        self.instructions = dataset['train']['instruction']
        self.responses = dataset['train']['response']
        self.categories = dataset['train']['category']
        
        # Initialize conversation history
        self.conversation = ConversationHistory()
        
        # Pre-compute embeddings
        print("Computing embeddings...")
        self.instruction_embeddings = self.sentence_model.encode(self.instructions)

    def find_best_response(self, question: str, top_k: int = 3) -> Tuple[str, float]:
        # Combine current question with conversation history
        context = self.conversation.get_context_string()
        if context:
            enhanced_question = f"{context}\nCurrent Question: {question}"
        else:
            enhanced_question = question
        
        # Get embedding for the enhanced question
        question_embedding = self.sentence_model.encode([enhanced_question])
        
        # Calculate similarities
        similarities = cosine_similarity(question_embedding, self.instruction_embeddings)[0]
        
        # Get top k most similar indices
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        # Get best matching response and its category
        best_response = self.responses[top_indices[0]]
        category = self.categories[top_indices[0]]
        confidence = similarities[top_indices[0]]
        
        # Add to conversation history
        self.conversation.add_interaction(question, best_response)
        
        return best_response, confidence, category

    def clear_history(self):
        self.conversation.clear()
        return "Conversation history cleared."

def main():
    print("Initializing Customer Support System...")
    model_path = r"C:\Users\erikf\Desktop\Bot_4_minilm"
    support_system = CustomerSupport(model_path)
    
    print("\nCustomer Support System")
    print("="*50)
    print("Available commands:")
    print("- 'quit': Exit the program")
    print("- 'clear': Clear conversation history")
    print("- 'history': Show conversation history")
    
    while True:
        question = input("\nYour question: ").strip()
        
        if question.lower() == 'quit':
            break
        elif question.lower() == 'clear':
            print(support_system.clear_history())
            continue
        elif question.lower() == 'history':
            history = support_system.conversation.get_context_string()
            if history:
                print("\nConversation History:")
                print("-" * 30)
                print(history)
            else:
                print("\nNo conversation history yet.")
            continue
            
        response, confidence, category = support_system.find_best_response(question)
        
        print("\nCategory:", category)
        print("Response:", response)
        print("Confidence:", f"{confidence:.2%}")

if __name__ == "__main__":
    main()