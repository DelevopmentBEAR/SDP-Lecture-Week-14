import os
from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain.messages import HumanMessage

load_dotenv()
LLM_MODEL = os.environ.get("AGENT_LLM_MODEL")