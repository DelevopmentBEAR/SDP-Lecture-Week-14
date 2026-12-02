import os
from dotenv import load_dotenv
import requests

load_dotenv()
BASE_API_URL = os.environ["BASE_API_URL"]

def get_order_status(order_id):
    url = f"{BASE_API_URL}/orders/status/{order_id}"
    response = requests.get(url)
    if response.status_code != 200:
        return {"error": f"Failed to fetch order status. Status code: {response.status_code}"}
    else:
        return response.json()
    
if __name__ == "__main__":
    response = get_order_status("1234567890")
    print(response)