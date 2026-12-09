import os
from dotenv import load_dotenv
import requests
from langchain.tools import tool
from pprint import pprint

load_dotenv()
BASE_API_URL = os.environ["BASE_API_URL"]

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

@tool(description=search_plants_by_price_tool_description)
def search_plants_by_price(query: dict) -> list | str:
    url = f"{BASE_API_URL}/search/price"
    response = requests.get(url,query)
    if response.status_code != 200:
        return {"error": f"Failed to fetch plant search results. Status code: {response.status_code}"}
    else:
        return response.json()
    
search_plants_by_name_tool_description = """Provide a plant name,
return a list of all matching plants in the store's database, and their prices, descriptions, scientific names, and care instructions;
whose contains the provided name. Makes partial matches, is not case sensitive, and ignores whitespace.
    e.g. "bird" matches "Bird of Paradise" 
    Will return a string error message if error calling the API."""
    
@tool(description=search_plants_by_name_tool_description)
def search_plants_by_name(name: str) -> list | str:
    url = f"{BASE_API_URL}/search/name"
    query = {"name": name}
    response = requests.get(url, query)
    if response.status_code != 200:
        return {"error": f"Failed to fetch plant search results. Status code: {response.status_code}"}
    else:
        return response.json()

if __name__ == "__main__":
    response = search_plants_by_price.invoke({
        "query": {"min_price": 35, "max_price": 40}
    })
    pprint(response)

    pprint(search_plants_by_name.invoke({"name": "bird"}))