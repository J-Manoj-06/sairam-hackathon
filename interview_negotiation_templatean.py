"""
===========================================
AI NEGOTIATION AGENT - INTERVIEW TEMPLATE
===========================================

Complete file with a working YourBuyerAgent (Diplomatic).
Optional: integrates with Ollama (Llama 3.1:8b) to generate humanlike messages.
"""
import json
import re
import os
import requests
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from enum import Enum
from abc import ABC, abstractmethod
import random

# ============================================
# PART 1: DATA STRUCTURES (DO NOT MODIFY)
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
# PART 2: BASE AGENT CLASS (DO NOT MODIFY)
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
# OPTIONAL: Ollama (Llama 3.1:8b) helper
# ============================================

# To enable LLM-crafted messages set environment variable USE_OLLAMA=1
USE_OLLAMA = os.getenv("USE_OLLAMA", "0") in ("1", "true", "True")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")

def ask_llama_system(system_prompt: str, user_prompt: str, timeout: int = 20) -> Optional[str]:
    """
    Ask Ollama / Llama (if available). Returns text or None on failure.
    Uses the /api/chat endpoint format (role-based messages).
    """
    if not USE_OLLAMA:
        return None
    try:
        payload = {
            "model": OLLAMA_MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "stream": False
        }
        resp = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        # Ollama-style response: choices -> message -> content
        if isinstance(data, dict) and "choices" in data and data["choices"]:
            return data["choices"][0]["message"].get("content", "").strip()
        # Fallback: maybe top-level "text"
        return (data.get("text") or "").strip()
    except Exception as e:
        # Don't fail the negotiation because LLM isn't available
        # print debug for local use
        print(f"[WARN] Ollama request failed: {e}")
        return None


# ============================================
# PART 3: YOUR IMPLEMENTATION STARTS HERE
# ============================================

class YourBuyerAgent(BaseBuyerAgent):
    """
    Diplomatic Buyer Agent:
    - Starts politely below market
    - Makes gradual, predictable concessions
    - Accepts reasonable offers within budget
    - Uses short catchphrases to keep character consistent

    Numeric behaviour:
    - Opening offer: ~82% of 'fair' price (calculated)
    - Concession schedule: moves toward seller offers slowly, grows with rounds
    - Accept rules: accept if seller_price <= budget and <= fair + 3% OR if very close to budget
    """

    def __init__(self, name: str):
        super().__init__(name)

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
        opening = int(fair * 0.82)
        opening = min(opening, context.your_budget)
        opening = max(1, opening)
        # Try asking Llama to craft a polite message (if enabled), fallback deterministic message
        system_prompt = self.get_personality_prompt()
        user_prompt = (f"Round {context.current_round+1}. Product: {context.product.name} "
                       f"({context.product.quality_grade}). I want to open with ₹{opening}. "
                       f"Return a 1-2 sentence buyer message that is polite.")
        llm_msg = ask_llama_system(system_prompt, user_prompt)
        if llm_msg:
            message = llm_msg
        else:
            message = (f"{self.personality['catchphrases'][0]} I'm interested in the "
                       f"{context.product.quantity} {context.product.name}. I can start at ₹{opening}. "
                       f"{self.personality['catchphrases'][1]}")
        return opening, message

    def respond_to_seller_offer(self, context: NegotiationContext, seller_price: int, seller_message: str) -> Tuple[DealStatus, int, str]:
        last_my = context.your_offers[-1] if context.your_offers else None
        rounds = context.current_round

        fair = self.calculate_fair_price(context.product)
        tolerance = int(fair * 0.03)  # 3% tolerance

        # 1) Accept if seller_price is within budget and reasonable
        if seller_price <= context.your_budget and seller_price <= fair + tolerance:
            accept_msg = f"Thank you — I accept ₹{seller_price}. Pleasure doing business."
            # use LLM to polish message optionally
            llm_msg = ask_llama_system(self.get_personality_prompt(), f"Accept at ₹{seller_price}. Keep 1 sentence polite.")
            return DealStatus.ACCEPTED, seller_price, (llm_msg or accept_msg)

        # 2) Accept if seller_price is under budget and extremely close to budget
        if seller_price <= context.your_budget and seller_price >= context.your_budget * 0.98:
            accept_msg = f"Alright, ₹{seller_price} works for me."
            llm_msg = ask_llama_system(self.get_personality_prompt(), f"Short acceptance: ₹{seller_price}.")
            return DealStatus.ACCEPTED, seller_price, (llm_msg or accept_msg)

        # 3) If near timeout, make a stronger final offer (never exceed budget)
        if rounds >= 8:
            # final_offer should be high but <= budget
            final_offer = min(context.your_budget, int(max(seller_price * 0.98, int(context.your_budget * 0.97))))
            if final_offer >= seller_price and seller_price <= context.your_budget:
                accept_msg = f"Given time, I'll accept ₹{seller_price}."
                llm_msg = ask_llama_system(self.get_personality_prompt(), f"Short acceptance: ₹{seller_price}.")
                return DealStatus.ACCEPTED, seller_price, (llm_msg or accept_msg)
            msg = f"I really want to close this — my final offer is ₹{final_offer}. Let's settle this."
            llm_msg = ask_llama_system(self.get_personality_prompt(), f"Final offer: ₹{final_offer}. One sentence, polite.")
            return DealStatus.ONGOING, final_offer, (llm_msg or msg)

        # 4) Normal counter-offer: move fractionally toward seller from previous offer (or opening)
        if last_my is None:
            base = int(fair * 0.82)
        else:
            base = last_my

        # concession factor grows with rounds (small early, larger later)
        concession_factor = 0.12 + (rounds * 0.03)  # e.g., round0 => 0.12, round5 => 0.27
        desired = int(base + (seller_price - base) * concession_factor)
        counter = max(1, min(desired, context.your_budget))

        # if counter already >= seller_price and seller_price <= budget, accept seller
        if counter >= seller_price and seller_price <= context.your_budget:
            accept_msg = f"That works — I accept ₹{seller_price}."
            llm_msg = ask_llama_system(self.get_personality_prompt(), f"Accept at ₹{seller_price}.")
            return DealStatus.ACCEPTED, seller_price, (llm_msg or accept_msg)

        # politely propose counter
        base_msg = f"{self.personality['catchphrases'][1]} I can go up to ₹{counter} right now. {self.personality['catchphrases'][0]}"
        llm_msg = ask_llama_system(self.get_personality_prompt(),
                                  f"Seller offered ₹{seller_price}. Propose ₹{counter} in a polite 1-2 sentence message.")
        return DealStatus.ONGOING, counter, (llm_msg or base_msg)

    def get_personality_prompt(self) -> str:
        return (
            "You are a diplomatic, polite buyer. Speak courteously, emphasize fairness and rapport, "
            "and use short catchphrases like 'I appreciate the quality here.' and 'Let's find a fair middle ground.' "
            "Avoid aggressive or threatening language. Keep messages 1-3 sentences."
        )

    # ------------------
    # Helper methods
    # ------------------
    def calculate_fair_price(self, product: Product) -> int:
        """
        Simple fair price calculation:
        - Start from base_market_price
        - Adjust by quality: A -> +5%, B -> -5%, Export -> +10%
        - Adjust by export_grade attribute (if present)
        - Clamp between base*0.7 and base*1.2 for safety
        """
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
        counter = min(int(last_offer * 1.1), context.your_budget)
        if counter >= seller_price * 0.95:
            counter = min(seller_price - 1000, context.your_budget)
            return DealStatus.ONGOING, counter, f"That's a bit steep for me. How about ₹{counter}?"
        return DealStatus.ONGOING, counter, f"I can go up to ₹{counter}, but that's pushing my budget."
    
    def get_personality_prompt(self) -> str:
        return """
        I am a cautious buyer who is very careful with money. I speak politely but firmly.
        I often say things like 'Let me think about that' or 'That's a bit steep for me'.
        I make small incremental offers and show concern about my budget.
        """

# ============================================
# PART 5: TESTING FRAMEWORK (DO NOT MODIFY)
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
            status, buyer_offer, buyer_msg = buyer_agent.respond_to_seller_offer(
                context, seller_price, seller_msg
            )
        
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
        "savings": buyer_budget - final_price if deal_made else 0,
        "savings_pct": ((buyer_budget - final_price) / buyer_budget * 100) if deal_made else 0,
        "below_market_pct": ((product.base_market_price - final_price) / product.base_market_price * 100) if deal_made else 0,
        "conversation": context.messages
    }
    
    return result


# ============================================
# PART 6: TEST YOUR AGENT
# ============================================

def test_your_agent():
    """Run this to test your agent implementation"""
    
    test_products = [
        Product(
            name="Alphonso Mangoes",
            category="Mangoes",
            quantity=100,
            quality_grade="A",
            origin="Ratnagiri",
            base_market_price=180000,
            attributes={"ripeness": "optimal", "export_grade": True}
        ),
        Product(
            name="Kesar Mangoes", 
            category="Mangoes",
            quantity=150,
            quality_grade="B",
            origin="Gujarat",
            base_market_price=150000,
            attributes={"ripeness": "semi-ripe", "export_grade": False}
        )
    ]
    
    your_agent = YourBuyerAgent("TestBuyer")
    
    print("="*60)
    print(f"TESTING YOUR AGENT: {your_agent.name}")
    print(f"Personality: {your_agent.personality['personality_type']}")
    print(f"USE_OLLAMA = {USE_OLLAMA}")
    print("="*60)
    
    total_savings = 0
    deals_made = 0
    
    for product in test_products:
        for scenario in ["easy", "medium", "hard"]:
            if scenario == "easy":
                buyer_budget = int(product.base_market_price * 1.2)
                seller_min = int(product.base_market_price * 0.8)
            elif scenario == "medium":
                buyer_budget = int(product.base_market_price * 1.0)
                seller_min = int(product.base_market_price * 0.85)
            else:  # hard
                buyer_budget = int(product.base_market_price * 0.9)
                seller_min = int(product.base_market_price * 0.82)
            
            print(f"\nTest: {product.name} - {scenario} scenario")
            print(f"Your Budget: ₹{buyer_budget:,} | Market Price: ₹{product.base_market_price:,}")
            
            result = run_negotiation_test(your_agent, product, buyer_budget, seller_min)
            
            if result["deal_made"]:
                deals_made += 1
                total_savings += result["savings"]
                print(f"✅ DEAL at ₹{result['final_price']:,} in {result['rounds']} rounds")
                print(f"   Savings: ₹{result['savings']:,} ({result['savings_pct']:.1f}%)")
                print(f"   Below Market: {result['below_market_pct']:.1f}%")
            else:
                print(f"❌ NO DEAL after {result['rounds']} rounds")
    
    print("\n" + "="*60)
    print("SUMMARY")
    print(f"Deals Completed: {deals_made}/6")
    print(f"Total Savings: ₹{total_savings:,}")
    print(f"Success Rate: {deals_made/6*100:.1f}%")
    print("="*60)


# ============================================
# PART 7 / 8 are comments (evaluation & submission)
# ============================================

if __name__ == "__main__":
    test_your_agent()
