# app.py
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional, Dict
from calculator.price_calculator import predict_price
from chatbot.chatbot_main import get_faq_response  # simple FAQ response function

app = FastAPI(title="House Price Calculator + Chatbot")

# -----------------------------
# Request model for price prediction
# -----------------------------
class PriceRequest(BaseModel):
    Bedroom: int
    Bathroom: int
    Floors: int
    Area_Aana: float
    Neighborhood: str
    optional_features: Optional[Dict[str, int]] = None  # optional yes/no flags

# -----------------------------
# Request model for FAQ/chatbot
# -----------------------------
class ChatRequest(BaseModel):
    message: str

# -----------------------------
# Health check
# -----------------------------
@app.get("/")
def root():
    return {"message": "House Price Calculator + FAQ Chatbot API is running."}

# -----------------------------
# Predict price endpoint
# -----------------------------
@app.post("/predict_price")
def predict_price_endpoint(request: PriceRequest):
    # Combine mandatory + optional features
    user_input = {
        "Bedroom": request.Bedroom,
        "Bathroom": request.Bathroom,
        "Floors": request.Floors,
        "Area_Aana": request.Area_Aana,
        "Neighborhood": request.Neighborhood
    }
    if request.optional_features:
        user_input.update(request.optional_features)

    price = predict_price(user_input)
    return {"predicted_price": f"NPR {price:,}"}

# -----------------------------
# Chatbot / FAQ endpoint
# -----------------------------
@app.post("/chat")
def chat_endpoint(request: ChatRequest):
    response = get_faq_response(request.message)
    return {"response": response}
