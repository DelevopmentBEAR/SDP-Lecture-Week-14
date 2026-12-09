import os
from dotenv import load_dotenv
import requests
from langchain.tools import tool
from pprint import pprint

# Load environment variables from .env file
load_dotenv()
# Get the base API URL from environment variables
BASE_API_URL = os.environ["BASE_API_URL"]

# Define the tool description for searching plants by price, which explains how to use the tool and what kind of response to expect.
search_plants_by_price_tool_description = """Search for plants within a given price range.
Returns a list of plants that fall within the specified minimum and maximum price range.
The query parameter should be a dictionary with the following keys:
- min_price: The minimum price of the plants to search for.
- max_price: The maximum price of the plants to search for.
Example query: {"min_price": 10, "max_price": 50}
The response will be a list of dictionaries, each containing the following information about the plant:
- name: The name of the plant.
- price: The price of the plant.
Will return a string error message if error calling the API.
"""

# Define a tool for searching plants by price, which makes an API call to the plant store's backend and returns the search results.
@tool(description=search_plants_by_price_tool_description)
# Looks for query parameters min_price and max_price in the query dictionary, and returns a list of plants that fall within the specified price range 
# as either list of dictionaries or a string error message if there was an error calling the API.
def search_plants_by_price(query: dict) -> list | str:
    # Make an API call to the plant store's backend to search for plants within the specified price range.
    url = f"{BASE_API_URL}/search/price"
    # Make a GET request to the API with the query parameters for min_price and max_price.
    response = requests.get(url,query)
    # Check the response status code to determine if the API call was successful. 
    # If not, return an error message; otherwise, return the JSON response containing the search results.
    if response.status_code != 200:
        return {"error": f"Failed to fetch plant search results. Status code: {response.status_code}"}
    else:
        return response.json()

# Define the tool description for searching plants by name, which explains how to use the tool and what kind of response to expect.    
search_plants_by_name_tool_description = """Provide a plant name,
return a list of all matching plants in the store's database, and their prices, descriptions, scientific names, and care instructions;
whose contains the provided name. Makes partial matches, is not case sensitive, and ignores whitespace.
    e.g. "bird" matches "Bird of Paradise" 
    Will return a string error message if error calling the API."""

# Define a tool for searching plants by name, which makes an API call to the plant store's backend and returns the search results.    
@tool(description=search_plants_by_name_tool_description)
# Looks for query parameter name in the query dictionary, and returns a list of plants whose names contain the specified name 
# or partial name as either list of dictionaries or a string error message if there was an error calling the API.
def search_plants_by_name(name: str) -> list | str:
    # Make an API call to the plant store's backend to search for plants whose names contain the specified name.
    url = f"{BASE_API_URL}/search/name"
    # Make a GET request to the API with the query parameter for name.
    query = {"name": name}
    # Check the response status code to determine if the API call was successful.
    response = requests.get(url, query)
    # If not, return an error message; otherwise, return the JSON response containing the search results.
    if response.status_code != 200:
        return {"error": f"Failed to fetch plant search results. Status code: {response.status_code}"}
    else:
        return response.json()

# If this script is run directly, test the search_plants_by_price and search_plants_by_name tools with sample queries and print the results.
if __name__ == "__main__":
    response = search_plants_by_price.invoke({
        "query": {"min_price": 35, "max_price": 40}
    })
    pprint(response)

    pprint(search_plants_by_name.invoke({"name": "bird"}))