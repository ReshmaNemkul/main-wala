# chatbot/chatbot_main.py

def get_faq_response(message: str) -> str:
    """Simple rule-based FAQ engine for chatbot."""
    msg = message.lower().strip()

    # ---- GREETINGS ----
    if any(word in msg for word in ["hello", "hi", "hey", "namaste"]):
        return "Hello! How can I help you regarding house information?"

    # ---- FAQs ----
    if "document" in msg or "papers" in msg:
        return "Required documents usually include land ownership certificate, tax clearance, ID proof, and purchase agreement."

    if "loan" in msg or "bank" in msg:
        return "Most banks in Nepal offer home loans up to 70% of property value with 8–14% interest rate."

    if "commission" in msg or "agent fee" in msg:
        return "Typical real-estate agent commission is around 1% to 3% depending on the property."

    if "tax" in msg or "registration" in msg:
        return "Registration tax for property transfer is usually around 4% in many municipalities."

    if "construction cost" in msg or "cost per sq ft" in msg:
        return "Average construction cost in Nepal ranges from NPR 2,000 to 3,500 per sq ft depending on quality."

    if "area" in msg or "aana" in msg or "ropani" in msg:
        return "1 Ropani = 16 Aana. 1 Aana = 342.25 sq ft."

    if "buy" in msg or "purchase process" in msg:
        return "The process includes agreement, document verification, bank approval (if loan), and final registration."

    if "seller" in msg or "owner" in msg:
        return "Sellers must provide Lalpurja, tax clearance, and verify land boundary before selling."

    if "broker" in msg:
        return "Brokers help with buyer-seller connection, document support, negotiation, and property visits."

     # ---- DEFAULT RESPONSE ----
    return "I'm here to answer FAQs about real estate. You can ask about documents, tax, loan, commission, area, etc."
