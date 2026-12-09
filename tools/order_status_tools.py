import os
from dotenv import load_dotenv
import requests
from langchain.tools import tool

# Load environment variables from .env file
load_dotenv()
# Get the base API URL from environment variables
BASE_API_URL = os.environ["BASE_API_URL"]

# Define the tool description for getting order status, which explains how to use the tool and what kind of response to expect.
order_status_tool_description = """Return the order status for the given order ID.
Returns a dictionart with the products ordered, the price and quantity of each,
the order date, and the order statys - processing, shipped, delivered, returned, etc.
If the order has been delivered or returned, the delivery date will also be included in the response.
If there is a problem getting the order details, a dictionary with an error message will be returned instead.
"""

# Define a tool for getting order status, which makes an API call to the plant store's backend and returns the order details.
@tool(description=order_status_tool_description)
# Looks for query parameter order_id in the query dictionary, and returns a dictionary with the order details for the specified order ID
# or a dictionary with an error message if there was an error calling the API.
def get_order_status(order_id: int) -> dict:
    # Make an API call to the plant store's backend to get the order status for the specified order ID.
    url = f"{BASE_API_URL}/orders/status/{order_id}"
    # Make a GET request to the API to retrieve the order status.
    response = requests.get(url)
    # Check the response status code to determine if the API call was successful.
    if response.status_code != 200:
        return {"error": f"Failed to fetch order status. Status code: {response.status_code}"}
    else:
        return response.json()

# If this script is run directly, get the order status for a sample order ID and print the response.    
if __name__ == "__main__":
    response = get_order_status("1234567890")
    print(response)