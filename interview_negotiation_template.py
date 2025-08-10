# -*- coding: utf-8 -*-
"""
AI NEGOTIATION AGENT - Standalone runnable version
- Ollama usage is optional; falls back to deterministic behavior if Ollama isn't available.
Save as negotiation_agent_manoj.py and run with: python negotiation_agent_manoj.py
"""

import sys
# ensure UTF-8 output where supported
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import json
import re
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from enum import Enum
from abc import ABC, abstractmethod
import random
import subprocess
import json


# Try to import ollama; it's optional
try:
    import ollama
    OLLAMA_AVAILABLE = True
except Exception:
    OLLAMA_AVAILABLE = False

OLLAMA_MODEL = "llama3"  # change to your local model name if available


# ============================================
# PART 1: DATA STRUCTURES
# ============================================

@dataclass
class Product:
    """Product being negotiated"""
    name: str
    category: str
    quantity: int
    quality_grade: str  # 'A', 'B', or 'Export'
    origin: str
    base_market_price: int  # Reference price for this product
    attributes: Dict[str, Any]

@dataclass
class NegotiationContext:
    """Current negotiation state"""
    product: Product
    your_budget: int  # Your maximum budget (NEVER exceed this)
    current_round: int
    seller_offers: List[int]  # History of seller's offers
    your_offers: List[int]  # History of your offers
    messages: List[Dict[str, str]]  # Full conversation history

class DealStatus(Enum):
    ONGOING = "ongoing"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    TIMEOUT = "timeout"


# ============================================
# PART 2: BASE AGENT CLASS
# ============================================

class BaseBuyerAgent(ABC):
    """Base class for all buyer agents"""

    def __init__(self, name: str):
        self.name = name
        self.personality = self.define_personality()

    @abstractmethod
    def define_personality(self) -> Dict[str, Any]:
        pass

    @abstractmethod
    def generate_opening_offer(self, context: NegotiationContext) -> Tuple[int, str]:
        pass

    @abstractmethod
    def respond_to_seller_offer(self, context: NegotiationContext, seller_price: int, seller_message: str) -> Tuple[DealStatus, int, str]:
        pass

    @abstractmethod
    def get_personality_prompt(self) -> str:
        pass


# ============================================
# PART 3: YOUR BUYER AGENT (Diplomatic, Ollama optional)
# ============================================

class YourBuyerAgent(BaseBuyerAgent):
    """
    Diplomatic Buyer Agent:
    - Starts politely below market
    - Makes gradual concessions
    - Accepts reasonable offers within budget
    - Uses short catchphrases to keep character consistent
    """

    def define_personality(self) -> Dict[str, Any]:
        return {
            "personality_type": "diplomatic",
            "traits": ["polite", "patient", "rapport-seeking", "pragmatic"],
            "negotiation_style": "Build rapport first, make reasonable offers, concede slowly to reach win-win.",
            "catchphrases": [
                "I appreciate the quality here.",
                "Let's find a fair middle ground."
            ]
        }

    def generate_opening_offer(self, context: NegotiationContext) -> Tuple[int, str]:
        fair = self.calculate_fair_price(context.product)
        prompt = (
            f"You are a diplomatic, polite buyer.\n"
            f"Product: {context.product.quantity} x {context.product.name} (quality: {context.product.quality_grade})\n"
            f"Market price: ₹{context.product.base_market_price}, Fair price: ₹{fair}, My budget: ₹{context.your_budget}\n"
            "Make an opening offer (numeric only) below fair price, polite tone, max 1-2 short sentences."
        )

        ai_reply = self.query_ollama(prompt, fallback_price=int(fair * 0.82))
        opening = self.extract_price(ai_reply)

        # Clamp to budget and safety range
        opening = min(opening, context.your_budget)
        opening = max(1, opening)

        # Message returned to the conversation: keep AI text (or deterministic fallback)
        msg = ai_reply
        return opening, msg

    def respond_to_seller_offer(self, context: NegotiationContext, seller_price: int, seller_message: str) -> Tuple[DealStatus, int, str]:
        fair = self.calculate_fair_price(context.product)
        prompt = (
            f"You are a diplomatic, polite buyer.\n"
            f"Product: {context.product.quantity} x {context.product.name} (quality: {context.product.quality_grade})\n"
            f"Market price: ₹{context.product.base_market_price}, Fair price: ₹{fair}, My budget: ₹{context.your_budget}\n"
            f"Seller's offer: ₹{seller_price} ('{seller_message}')\n"
            f"My last offer: ₹{context.your_offers[-1] if context.your_offers else 'None'}\n"
            f"Round: {context.current_round}\n"
            "Respond either with 'ACCEPT' (if appropriate) or give a polite numeric COUNTER offer.\n"
            "Keep message short (1-2 sentences)."
        )

        ai_reply = self.query_ollama(prompt, fallback_price=int((context.your_offers[-1] if context.your_offers else self.calculate_fair_price(context.product) * 0.82) * 1.08))
        counter = self.extract_price(ai_reply)

        # Immediate acceptance rules (safety)
        tolerance = int(fair * 0.03)  # 3% tolerance
        if seller_price <= context.your_budget and seller_price <= fair + tolerance:
            return DealStatus.ACCEPTED, seller_price, f"Thank you — I accept ₹{seller_price}. Pleasure doing business."

        # If AI suggests >= seller price and seller within budget -> accept
        if counter >= seller_price and seller_price <= context.your_budget:
            return DealStatus.ACCEPTED, seller_price, f"That works — I accept ₹{seller_price}."

        # If in late rounds, be more flexible but never exceed budget
        if context.current_round >= 8:
            final_offer = min(context.your_budget, max(counter, int(context.your_budget * 0.97)))
            final_offer = max(1, final_offer)
            return DealStatus.ONGOING, final_offer, f"I really want to close this — my final offer is ₹{final_offer}. Let's settle this."

        # Normal counter, clamp to budget
        counter = min(counter, context.your_budget)
        counter = max(1, counter)

        # If counter is >= seller price and seller_price <= budget, accept
        if counter >= seller_price and seller_price <= context.your_budget:
            return DealStatus.ACCEPTED, seller_price, f"Okay, I accept ₹{seller_price}."

        # Polite reply
        return DealStatus.ONGOING, counter, ai_reply

    def query_ollama(self, prompt: str, fallback_price: int) -> str:
        """
        Query Ollama if available. If Ollama fails/not available, return deterministic fallback string.
        fallback_price is used to build the fallback reply text.
        """
        # If Ollama not installed or not working, return fallback text
        if not OLLAMA_AVAILABLE:
            return f"{self.personality['catchphrases'][0]} I can offer ₹{fallback_price}."

        # Attempt to call Ollama; if it errors, return fallback
        try:
            response = ollama.chat(
                model=OLLAMA_MODEL,
                messages=[
                    {"role": "system", "content": self.get_personality_prompt()},
                    {"role": "user", "content": prompt}
                ],
                # You might pass other params depending on your local model
            )
            # Ollama returns a dict; guard for different shapes
            if isinstance(response, dict):
                # preferred path
                content = response.get("message", {}).get("content") or response.get("output") or ""
                return content.strip() if content else f"{self.personality['catchphrases'][0]} I can offer ₹{fallback_price}."
            # if it's a string, return it
            if isinstance(response, str):
                return response.strip()
            # fallback
            return f"{self.personality['catchphrases'][0]} I can offer ₹{fallback_price}."
        except Exception as e:
            # Ollama failed (e.g., model too large / server not running)
            return f"{self.personality['catchphrases'][0]} I can offer ₹{fallback_price}."

    def extract_price(self, text: str) -> int:
        # remove commas, rupee symbol, other non-digit punctuation
        s = text.replace(",", "").replace("₹", "").strip()
        # Find first numeric value
        match = re.search(r"(-?\d+(\.\d+)?)", s)
        if not match:
            return 0
        try:
            return int(float(match.group(1)))
        except Exception:
            return 0

    def get_personality_prompt(self) -> str:
        return (
            "You are a diplomatic, polite buyer. Speak courteously, emphasize fairness and rapport, "
            "and use short catchphrases like 'I appreciate the quality here.' and 'Let's find a fair middle ground.' "
            "Avoid aggressive or threatening language. Keep messages 1-2 short sentences."
        )

    def calculate_fair_price(self, product: Product) -> int:
        base = product.base_market_price
        grade_adj = {"A": 1.05, "B": 0.95, "Export": 1.10}
        multiplier = grade_adj.get(product.quality_grade, 1.0)
        if product.attributes.get("export_grade"):
            multiplier += 0.02
        fair = int(base * multiplier)
        fair = max(int(base * 0.7), min(int(base * 1.2), fair))
        return fair


# ============================================
# PART 4: EXAMPLE SIMPLE AGENT (FOR REFERENCE)
# ============================================

class ExampleSimpleAgent(BaseBuyerAgent):
    def define_personality(self) -> Dict[str, Any]:
        return {
            "personality_type": "cautious",
            "traits": ["careful", "budget-conscious", "polite"],
            "negotiation_style": "Makes small incremental offers, very careful with money",
            "catchphrases": ["Let me think about that...", "That's a bit steep for me"]
        }

    def generate_opening_offer(self, context: NegotiationContext) -> Tuple[int, str]:
        opening = int(context.product.base_market_price * 0.6)
        opening = min(opening, context.your_budget)
        return opening, f"I'm interested, but ₹{opening} is what I can offer. Let me think about that..."

    def respond_to_seller_offer(self, context: NegotiationContext, seller_price: int, seller_message: str) -> Tuple[DealStatus, int, str]:
        if seller_price <= context.your_budget and seller_price <= context.product.base_market_price * 0.85:
            return DealStatus.ACCEPTED, seller_price, f"Alright, ₹{seller_price} works for me!"
        last_offer = context.your_offers[-1] if context.your_offers else 0
        counter = min(int(last_offer * 1.1) if last_offer else int(context.product.base_market_price * 0.65), context.your_budget)
        if counter >= seller_price * 0.95:
            counter = min(seller_price - 1000, context.your_budget)
            return DealStatus.ONGOING, counter, f"That's a bit steep for me. How about ₹{counter}?"
        return DealStatus.ONGOING, counter, f"I can go up to ₹{counter}, but that's pushing my budget."

    def get_personality_prompt(self) -> str:
        return "I am a cautious buyer who is very careful with money. I speak politely but firmly."


# ============================================
# PART 5: TESTING FRAMEWORK
# ============================================

class MockSellerAgent:
    """A simple mock seller for testing your agent"""
    def __init__(self, min_price: int, personality: str = "standard"):
        self.min_price = min_price
        self.personality = personality

    def get_opening_price(self, product: Product) -> Tuple[int, str]:
        price = int(product.base_market_price * 1.5)
        return price, f"These are premium {product.quality_grade} grade {product.name}. I'm asking ₹{price}."

    def respond_to_buyer(self, buyer_offer: int, round_num: int) -> Tuple[int, str, bool]:
        if buyer_offer >= self.min_price * 1.1:  # Good profit
            return buyer_offer, f"You have a deal at ₹{buyer_offer}!", True
        if round_num >= 8:  # Close to timeout
            counter = max(self.min_price, int(buyer_offer * 1.05))
            return counter, f"Final offer: ₹{counter}. Take it or leave it.", False
        else:
            counter = max(self.min_price, int(buyer_offer * 1.15))
            return counter, f"I can come down to ₹{counter}.", False


def run_negotiation_test(buyer_agent: BaseBuyerAgent, product: Product, buyer_budget: int, seller_min: int) -> Dict[str, Any]:
    seller = MockSellerAgent(seller_min)
    context = NegotiationContext(
        product=product,
        your_budget=buyer_budget,
        current_round=0,
        seller_offers=[],
        your_offers=[],
        messages=[]
    )

    # Seller opens
    seller_price, seller_msg = seller.get_opening_price(product)
    context.seller_offers.append(seller_price)
    context.messages.append({"role": "seller", "message": seller_msg})

    deal_made = False
    final_price = None

    for round_num in range(10):  # Max 10 rounds
        context.current_round = round_num + 1

        # Buyer responds
        if round_num == 0:
            buyer_offer, buyer_msg = buyer_agent.generate_opening_offer(context)
            status = DealStatus.ONGOING
        else:
            status, buyer_offer, buyer_msg = buyer_agent.respond_to_seller_offer(context, seller_price, seller_msg)

        # append buyer offer & message
        context.your_offers.append(buyer_offer)
        context.messages.append({"role": "buyer", "message": buyer_msg})

        if status == DealStatus.ACCEPTED:
            deal_made = True
            final_price = seller_price
            break

        # Seller responds
        seller_price, seller_msg, seller_accepts = seller.respond_to_buyer(buyer_offer, round_num)

        if seller_accepts:
            deal_made = True
            final_price = buyer_offer
            context.messages.append({"role": "seller", "message": seller_msg})
            break

        context.seller_offers.append(seller_price)
        context.messages.append({"role": "seller", "message": seller_msg})

    result = {
        "deal_made": deal_made,
        "final_price": final_price,
        "rounds": context.current_round,
        "savings": (buyer_budget - final_price) if deal_made and final_price is not None else 0,
        "savings_pct": ((buyer_budget - final_price) / buyer_budget * 100) if deal_made and final_price is not None else 0,
        "below_market_pct": ((product.base_market_price - final_price) / product.base_market_price * 100) if deal_made and final_price is not None else 0,
        "conversation": context.messages
    }
    return result


# ============================================
# PART 6: RUN TESTS
# ============================================


def generate_with_ollama(prompt, model_name="llama3.1:8b"):
    """Generate a response using the Ollama CLI."""
    try:
        # Call ollama via subprocess
        result = subprocess.run(
            ["ollama", "run", model_name],
            input=prompt.encode('utf-8'),
            capture_output=True,
            check=True
        )
        return result.stdout.decode('utf-8').strip()
    except subprocess.CalledProcessError as e:
        return f"[Ollama Error] {e.stderr.decode('utf-8')}"

def test_your_agent():
    # --- CONFIG ---
    buyer_budget = 450
    USE_OLLAMA = True   # Set to True to use Ollama
    MODEL_NAME = "llama3.1:8b"

    # --- CREATE PRODUCT ---
    product = Product(
        name="Alphonso Mangoes",
        category="Fruit",
        origin="India",
        quantity=10,
        base_market_price=500,
        quality_grade="A",
        attributes={"export_grade": True}
    )

    # --- CREATE AGENT ---
    agent = YourBuyerAgent(name="TestBuyer")

    # --- CONFIRMATION PRINTS ---
    print(f"TESTING YOUR AGENT: {agent.__class__.__name__}")
    print(f"Personality: {agent.personality['personality_type']}")
    print(f"USE_OLLAMA = {USE_OLLAMA}")
    if USE_OLLAMA:
        print(f"MODEL: {MODEL_NAME}")

    # --- CREATE CONTEXT ---
    context = NegotiationContext(
        product=product,
        your_budget=buyer_budget,
        current_round=1,
        seller_offers=[],
        your_offers=[],
        messages=[]
    )

    # --- FAIR PRICE ---
    fair_price = agent.calculate_fair_price(product)

    # --- OPENING OFFER ---
    if USE_OLLAMA:
        # Use Ollama to generate the offer message
        prompt = (
            f"You are a {agent.personality['personality_type']} buyer negotiating for {product.name}.\n"
            f"Market price: ₹{product.base_market_price}, Your budget: ₹{buyer_budget}, Fair price: ₹{fair_price}.\n"
            f"Generate an opening offer price (in rupees) and a short polite negotiation message."
        )
        ollama_response = generate_with_ollama(prompt, MODEL_NAME)
        # Example parsing — you can adapt based on your model’s style
        opening_offer = fair_price * 0.82  # some default calc if model doesn't give a number
        opening_msg = ollama_response
    else:
        # Use local agent logic
        opening_offer, opening_msg = agent.generate_opening_offer(context)

    # --- PRINT RESULTS ---
    print(f"Your Budget: ₹{buyer_budget:,} | Market Price: ₹{product.base_market_price:,}")
    print(f"Calculated Fair Price: ₹{fair_price}")
    print(f"Opening Offer: ₹{opening_offer} — {opening_msg}")

if __name__ == "__main__":
    test_your_agent()
