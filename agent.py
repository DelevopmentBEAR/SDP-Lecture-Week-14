import os
from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from tools.order_status_tools import get_order_status
from tools.plant_search_tools import search_plants_by_price, search_plants_by_name
from plant_search_rag.plant_search_rag import plant_rag_query
from return_policy_rag.return_rag import return_policy_rag_query


# Load environment variables from .env file
load_dotenv()
# Get the LLM model name from environment variables
LLM_MODEL = os.environ.get("AGENT_LLM_MODEL")

# Define the system prompt for the agent, which provides instructions on how the agent should behave and respond to user queries.
agent_system_prompt = """
    You are a friendly, helpful assistant for a houseplant store. 
    Only provide information that exists in the store's database.
    If the user asks about anything that is not related to plants, or the store's products,
    politely refuse to answer, and remind them that you can only help with plants and the store's products.
    Don't make assumptions about the user's order ID, always ask before looking up order information.
    Keep all of the responses simple and non-technical, focus on practical and easy to understand advice.
    """

# Create the agent using the specified LLM model, tools, system prompt, and an in-memory checkpointer to save the conversation state.    
agent = create_agent(
    model=LLM_MODEL,
    tools=[
        get_order_status,
        search_plants_by_price,
        search_plants_by_name,
        plant_rag_query,
        return_policy_rag_query
        ],
    system_prompt=agent_system_prompt,
    checkpointer=InMemorySaver()
)

# Define a function to generate a response from the agent based on user input and a unique thread ID.
def generate_response(user_message, thread_id): # e.g. "What is the best way to care for a fiddle leaf fig?"
    
    # Create a HumanMessage object with the user's message to send to the agent.
    human_message = HumanMessage(user_message)
    
    # Create a configuration dictionary that includes the unique thread ID for this conversation. 
    # This allows the agent to maintain context across multiple messages in the same conversation thread.
    config = {
        "configurable": {
            "thread_id": str(thread_id)
        }
    }
    
    # Invoke the agent with the user's message and the configuration, and get the response.
    response = agent.invoke({"messages": [human_message]}, config)
    
    # Extract the messages from the agent's response and print them for debugging purposes.
    messages = response["messages"]
    # Print the messages in a pretty format for debugging purposes.
    for message in messages:
        print(message.pretty_repr())
        
    # Extract the last message from the agent's response, which is the AI's reply to the user's query, and return it as a string.    
    ai_message = messages[-1] # -1 The last thing in the list
    # Extract the text of the AI's message and return it as a string.
    ai_message_text = ai_message.text
    print(ai_message_text)
    return ai_message_text
    
# If this script is run directly, generate a response to a sample user message about an order status.    
if __name__ == "__main__":
    user_message = "Where is my order with ID 1234567890?"
    generate_response(user_message, "standalone-thread")