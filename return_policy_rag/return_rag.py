import json
import os
from dotenv import load_dotenv
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain.tools import tool

# Load environment variables from .env file
load_dotenv()

# Get the embeddings model and RAG LLM model names from environment variables
EMBEDDINGS_MODEL = os.environ.get("EMBEDDINGS_MODEL")
RAG_LLM_MODEL = os.environ.get("RAG_LLM_MODEL")

# Define the system prompt for the RAG agent, which provides instructions on how the agent should behave and respond to user queries.
directory = Path(__file__).resolve().parent # the directory where this file is located
return_policy_document = os.path.join(directory, 'return_policy_doc.md')

return_rag_system_prompt = """Answer the customer's question using only the context provided.
If the question is related to returns and refunds but can't be answered from the context,
then direct the customer to the product support team.
If the question is not related to returns and refunds, respond with "I can't answer that".
No hallucinating, be truthful, and do not create new information.
"""

return_rage_tool_docstring = """Answer customer questions about returns and refunds for plants,
and our return policies and refund policies.
If the customer's question cannot be answered by this tool, or is not related to returns and refunds,
this tool will answer with "I can't answer that".
"""

def create_retriever(generate_embeddings=False):
    
    gemini_embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDINGS_MODEL)
    collection_name = 'return_policy_documents'
    persist_directory=os.path.join(directory, 'return_policy_embeddings')
    
    if generate_embeddings:
        with open(return_policy_document) as file:
            policy_document = file.read()
        
        headers_to_split_on = [('#', 'Header 1'), ('##', 'Header 2')]
        markdown_splitter = MarkdownHeaderTextSplitter(headers_to_split_on)
        
        documents = markdown_splitter.split_text(policy_document)
        
        vector_store = Chroma.from_documents(
            collection_name=collection_name,
            documents=documents, # IDs added automatically
            embedding=gemini_embeddings,
            persist_directory=persist_directory
        )
        
    else: 
        vector_store = Chroma(
            collection_name=collection_name,
            embedding_function=gemini_embeddings,
            persist_directory=persist_directory
        )
        
    retriever = vector_store.as_retriever(search_type='similarity', search_kwargs={'k': 3})
    return retriever

def create_rag_chain(retriever):
    
    rag_prompt = PromptTemplate(
        template="""{instructions}
        
        Use this context to answer the question:
        {context}
        
        Customer question:
        {question}
        
        Response:
        """,
        input_variables=['instructions', 'context', 'question']
    )
    
    llm = ChatGoogleGenerativeAI(model=RAG_LLM_MODEL)
    
    plant_return_rag_chain = (
        {
            'instructions': lambda x: return_rag_system_prompt,
            'context': retriever,
            'question': RunnablePassthrough()
        }
        | rag_prompt
        | llm
        | StrOutputParser()
    )
    return plant_return_rag_chain

retriever = create_retriever(True)
return_rag_chain = create_rag_chain(retriever)

@tool(description=return_rage_tool_docstring)
def return_policy_rag_query(query: str) -> str:
    return return_rag_chain.invoke(query)