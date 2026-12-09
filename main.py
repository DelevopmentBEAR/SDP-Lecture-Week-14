from agent import generate_response
import rich
from rich.markdown import Markdown
from uuid import uuid4

def agent_chat():
    print("Welcome to the AI Plant Store Assistant! How can I help you today?")
    
    # Generate a unique thread ID for this conversation
    thread_id = uuid4()  # Generate a unique thread ID for this conversation
    # print(f"Thread ID: {thread_id}\n")  # Display the thread ID to the user
    
    # Start a loop to continuously accept user input and generate responses
    while True:
        # Prompt the user for input
        user_message = input(">> ")
        # If the user input is empty, exit the loop and end the chat
        if not user_message.strip():
            print("Goodbye!")
            break
        # Generate a response from the agent based on the user input and thread ID
        ai_message_text = generate_response(user_message, str(thread_id))
        # Display the AI's response in a formatted way using rich
        rich.print(Markdown(f"**AI:** {ai_message_text}"))

# Start the chat interface if this script is run directly        
if __name__ == "__main__":
    agent_chat()