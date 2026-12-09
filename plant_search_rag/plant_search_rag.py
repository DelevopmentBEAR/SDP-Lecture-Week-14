import json
import os
from dotenv import load_dotenv
from pathlib import Path

from langchain_core.documents import Document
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
plant_database_file =os.path.join(directory, "plants.json")

# System prompt for the RAG agent, which instructs it to answer customer questions using only the information in the plant database.
plant_rag_system_prompt = """
Answers the cusomer question using only the information in the plant database. 
If the answer is not in the database, say "I don't know" and do not make up an answer.
If the customer asks about anything that is not related to plants, or the store's products,
politely refuse to answer, and remind them that you can only help with plants and the store's products.
Keep all of the responses simple and non-technical, focus on practical and easy to understand advice.
""" 

# Explains to the Agent what this tool does, and how to use it. This is used in the Agent's system prompt.
plant_rag_tool_docstring = """Search for information about plants in the store's database.
The query parameter should be a string containing the customer's question.
The response will be a string containing the answer to the customer's question, based on the information in the plant database.
If the answer is not in the database, say "I don't know" and do not make up an answer.
If the customer asks about anything that is not related to plants, or the store's products, politely refuse to answer, and remind them that you can only help with plants and the store's products.
Example query: "What is the best way to care for a fiddle leaf fig?"
The response will be a string containing the answer to the customer's question, based on the information in the plant database.
"""

# Formats json data about a plant into a human-readable string, which includes the plant's name, description, scientific name, and care instructions.
def plant_json_to_text(plant):

    return f"""
    Plant name: {plant['name']} 
    Description: {plant['description']} 
    Scientific name: {plant['scientific_name']}
    Care, light levels: {plant['care']['light']}
    Care, water needs: {plant['care']['water']}
    Care, soil: {plant['care']['soil']}
    Care, prefered temperature and humidity: {plant['care']['temperature_and_humidity']}
    Care, tips: {plant['care']['tips']}
    """

# A retriever function that searches the plant database for information about plants based on a customer's question. 
# It uses embeddings to find the most relevant plant information and returns it as a string.
def create_retriever(generate_embeddings=False):
    # Collection name for the Chroma database, which stores the plant embeddings and metadata.
    collection_name = "plant_details"
    # persist_directory is the directory where the plant embeddings will be stored. It is a subdirectory called "plant_embeddings" in the same directory as this script.
    persist_dicrectory = os.path.join(directory, "plant_embeddings")
    
    # gemini_embeddings is an instance of the GoogleGenerativeAIEmbeddings class, which is used to generate embeddings for the plant data.
    gemini_embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDINGS_MODEL)
    
    # Do we need to generate embeddings?
    if generate_embeddings: # Creates and saves new embedding
        
        # Load the plant database from the plants.json file, which contains information about various plants in the store's database.
        data =json.load(open(plant_database_file))
        # Convert each plant's JSON data into a human-readable string.
        texts = [plant_json_to_text(plant) for plant in data] 
        # For each plant in the database, convert its JSON data into a human-readable string and add it to the texts list.
        
        # Create a list of Document objects, each containing the text of a plant's information.
        documents = [Document(page_content=text) for text in texts] 
        
        # Create a Chroma vector store from the list of Document objects, using the specified embeddings model and persist directory.
        venctor_store = Chroma.from_documents(
            collection_name=collection_name,
            documents=documents,
            embedding_function=gemini_embeddings,
            persist_directory=persist_dicrectory,
        ) 
        
    else: # Assume the embeddings have already been generated and are stored in the persist_directory.
        # Creates a Chroma vector store from the existing embeddings stored in the persist directory, using the specified embeddings model.
        venctor_store = Chroma(
            collection_name=collection_name,
            embedding_function=gemini_embeddings,
            persist_directory=persist_dicrectory,
        )
    
    # Example question/query for testing    
    # query = 'What is a good plant for a sunny window?'
    # results = venctor_store.max_marginal_relevance_search(query, k=5)
    # for res in results:
    #     print(res)
        
    # fetch_k = initially picks this many documents that relate to the question
    # k = then picks this number from the initial selection, favoring varity
    retriever = venctor_store.as_retriever(search_type='mmr', search_kwargs={'k': 5, 'fetch_k': 15}) 
    return retriever

def create_rag_chain(retriever):
    
    rag_prompt = PromptTemplate(
        template="""{instructions}
        
        Use this context to answer the question
        
        {context}
        
        Customer question:
        
        {question}
        
        Response:
        """,
        input_variables=['instructions', 'context', 'question']
    )
    
    llm = ChatGoogleGenerativeAI(model=RAG_LLM_MODEL)
    
    plant_rag_chain = (
        {
            'instructions': lambda x: plant_rag_system_prompt,
            'context': retriever,
            'question': RunnablePassthrough()
        }
        | rag_prompt
        | llm
        | StrOutputParser()
    )
    
    # LangChain Express Language LCEL
    
    return plant_rag_chain

retriever = create_retriever(False) # Already generated the embedding
plant_rag_chain = create_rag_chain(retriever)

@tool(description=plant_rag_tool_docstring)
def plant_rag_query(query: str) -> str:
    return plant_rag_chain.invoke(query)

if __name__ == '__main__':
    # create_retriever(True)
    query = 'What is an easy plant for a sunny window?'
    # print("Query: ", query)
    rag_result = plant_rag_query.invoke(query)
    print('Rag result: ', rag_result)