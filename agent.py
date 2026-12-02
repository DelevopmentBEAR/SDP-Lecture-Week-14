import os
from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain.messages import HumanMessage
from tools.order_status_tools import get_order_status

load_dotenv()
LLM_MODEL = os.environ.get("AGENT_LLM_MODEL")

agent_system_prompt = """
    You are a friendly, helpful assistant for a houseplant store. 
    Only provide information that exists in the store's database.
    If the user asks about anything that is not related to plants, or the store's products,
    politely refuse to answer, and remind them that you can only help with plants and the store's products.
    Don't make assumptions about the user's order ID, always ask before looking up order information.
    Keep all of the responses simple and non-technical, focus on practical and easy to understand advice.
    """
    
agent = create_agent(
    model=LLM_MODEL,
    tools=[
        get_order_status,
        ],
    system_prompt=agent_system_prompt
)

def generate_response(user_message): # e.g. "What is the best way to care for a fiddle leaf fig?"
    
    human_message = HumanMessage(user_message)
    response = agent.invoke({"messages": [human_message]})
    
    messages = response["messages"]
    for message in messages:
        print(message.pretty_repr())
        
    ai_message = messages[-1] # -1 The last thing in the list
    ai_message_text = ai_message.text
    print(ai_message_text)
    
if __name__ == "__main__":
    user_message = "What is the best way to care for a fiddle leaf fig?"
    generate_response(user_message)