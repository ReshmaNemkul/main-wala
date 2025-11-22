import json
import os
import re
from calculator.price_calculator import predict_price

# -----------------------------
# Load FAQ data
# -----------------------------
FAQ_FILE = os.path.join(os.path.dirname(__file__), "..", "data", "faq_data.json")
with open(FAQ_FILE, "r") as f:
    FAQ_DATA = json.load(f)

# -----------------------------
# Greeting keywords
# -----------------------------
GREETINGS = ["hi", "hello", "hey", "good morning", "good afternoon", "good evening"]

# -----------------------------
# Price question patterns
# -----------------------------
PRICE_PATTERNS = [
    r"price.*house.*in (\w+)",
    r"how much.*house.*in (\w+)",
    r"house.*cost.*in (\w+)"
]

# -----------------------------
# Main function
# -----------------------------
def get_faq_response(message: str) -> str:
    msg = message.lower().strip()

    # 1️⃣ Check greetings
    if any(greet in msg for greet in GREETINGS):
        return "Hello! I can help you predict house prices or answer FAQs. How can I help you today?"

    # 2️⃣ Check for price prediction
    for pattern in PRICE_PATTERNS:
        match = re.search(pattern, msg)
        if match:
            neighborhood = match.group(1).capitalize()
            # Use default values for other features
            sample_input = {
                "Bedroom": 3,
                "Bathroom": 2,
                "Floors": 1,
                "Area_Aana": 8,
                "Neighborhood": neighborhood
            }
            try:
                price = predict_price(sample_input)
                return f"The estimated price of a house in {neighborhood} is NPR {price:,}."
            except Exception as e:
                return f"Sorry, I couldn't predict the price due to: {str(e)}"

    # 3️⃣ Check FAQ
    for faq in FAQ_DATA:
        keywords = faq.get("keywords", [])
        if any(k.lower() in msg for k in keywords):
            return faq.get("answer", "Sorry, I don't know the answer to that.")

    # 4️⃣ Fallback
    return "Sorry, I didn't understand that. Can you rephrase?"
