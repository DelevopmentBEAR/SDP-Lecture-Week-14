from agent import generate_response
import rich
from rich.markdown import Markdown
from uuid import uuid4

def agent_chat():
    print("Welcome to the AI Plant Store Assistant! How can I help you today?")
    
    thread_id = uuid4()  # Generate a unique thread ID for this conversation
    print(f"Thread ID: {thread_id}\n")  # Display the thread ID to the user
    
    while True:
        user_message = input(">> ")
        if not user_message.strip():
            print("Goodbye!")
            break
        ai_message_text = generate_response(user_message, str(thread_id))
        rich.print(Markdown(f"**AI:** {ai_message_text}"))
        
if __name__ == "__main__":
    agent_chat()