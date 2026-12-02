import os
from dotenv import load_dotenv
import requests
from langchain.tools import tool

load_dotenv()
BASE_API_URL = os.environ["BASE_API_URL"]

order_status_tool_description = """Return the order status for the given order ID.
Returns a dictionart with the products ordered, the price and quantity of each,
the order date, and the order statys - processing, shipped, delivered, returned, etc.
If the order has been delivered or returned, the delivery date will also be included in the response.
If there is a problem getting the order details, a dictionary with an error message will be returned instead.
"""

@tool(description=order_status_tool_description)
def get_order_status(order_id: int) -> dict:
    url = f"{BASE_API_URL}/orders/status/{order_id}"
    response = requests.get(url)
    if response.status_code != 200:
        return {"error": f"Failed to fetch order status. Status code: {response.status_code}"}
    else:
        return response.json()
    
if __name__ == "__main__":
    response = get_order_status("1234567890")
    print(response)