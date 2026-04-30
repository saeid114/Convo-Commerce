"""
flow_engine.py
State machine for managing multi-step conversation flows.
Supports branching logic, context tracking, and A/B variant routing.
"""

import random
from typing import Dict, Optional, List, Callable
from dataclasses import dataclass, field
from enum import Enum


class FlowState(Enum):
    START = "start"
    AWAITING_INPUT = "awaiting_input"
    PROCESSING = "processing"
    COMPLETE = "complete"
    ESCALATED = "escalated"


@dataclass
class ConversationContext:
    """Tracks conversation state and collected information."""
    session_id: str
    flow_name: str = ""
    variant: str = "default"
    state: FlowState = FlowState.START
    step: str = "init"
    language: str = "en"
    collected: Dict = field(default_factory=dict)
    history: List[Dict] = field(default_factory=list)
    turn_count: int = 0
    conversion_events: List[str] = field(default_factory=list)
    escalation_reason: str = ""
    consecutive_low_confidence: int = 0

    def add_turn(self, role: str, text: str, intent: str = "", confidence: float = 0):
        self.history.append({
            "role": role, "text": text,
            "intent": intent, "confidence": confidence,
            "turn": self.turn_count,
        })
        self.turn_count += 1

    def track_conversion(self, event: str):
        self.conversion_events.append(event)


# ---------------------------------------------------------------------------
# Response templates (English — see templates/ for other languages)
# ---------------------------------------------------------------------------

TEMPLATES = {
    "en": {
        "greeting": "Hi! Welcome to ShopEase. How can I help you today?",
        "greeting_returning": "Welcome back! How can I help you today?",
        "ask_order_number": "Could you share your order number? It starts with ORD-.",
        "order_found": "I found your order {order_id}. It was placed on {date} and is currently {status}. {details}",
        "order_not_found": "I couldn't find that order number. Could you double-check it?",
        "product_ask_budget": "Great choice! What's your budget range?",
        "product_ask_category": "What type of product are you looking for?",
        "product_results": "Here are some top picks for you:\n{products}\nWould you like details on any of these?",
        "product_detail": "{name} — {price}\n{description}\nRated {rating}/5 by {reviews} customers. {availability}",
        "add_to_cart": "Added {product} to your cart! Your total is {total}. Ready to checkout or keep browsing?",
        "refund_empathy": "I'm sorry to hear about that. Let me help you get this resolved.",
        "refund_ask_order": "Could you share your order number so I can look into a refund?",
        "refund_processing": "I've initiated a refund for order {order_id}. You'll see the credit in 3-5 business days.",
        "cancel_direct": "I understand you'd like to cancel. Before I process that, here's what you'll lose: {benefits}. Would you still like to proceed?",
        "cancel_empathetic": "I'm sorry to hear that. Can I ask what hasn't been working for you? I'd love to see if there's something we can do.",
        "cancel_offer": "Based on your feedback, how about {offer}? No pressure — if you'd still like to cancel, I'll process it right away.",
        "cancel_confirmed": "Your {plan} has been cancelled. Your benefits remain active until {end_date}. We'd love to have you back anytime.",
        "cancel_retained": "Great! I've applied {offer} to your account. Glad we could work something out!",
        "escalate": "I'm connecting you with a specialist who can help. Your reference number is {ref}. Please hold.",
        "fallback": "I'm not sure I understood that. Could you rephrase, or would you like to speak with an agent?",
        "farewell": "Thanks for chatting with us! Have a wonderful day!",
        "anything_else": "Is there anything else I can help with?",
    },
    "es": {
        "greeting": "¡Hola! Bienvenido a ShopEase. ¿Cómo puedo ayudarte hoy?",
        "ask_order_number": "¿Podrías compartir tu número de pedido? Comienza con ORD-.",
        "fallback": "No estoy seguro de haber entendido. ¿Podrías reformular tu pregunta?",
        "farewell": "¡Gracias por chatear con nosotros! ¡Que tengas un excelente día!",
        "anything_else": "¿Hay algo más en lo que pueda ayudarte?",
    },
    "fr": {
        "greeting": "Bonjour ! Bienvenue chez ShopEase. Comment puis-je vous aider ?",
        "ask_order_number": "Pourriez-vous me donner votre numéro de commande ? Il commence par ORD-.",
        "fallback": "Je ne suis pas sûr d'avoir compris. Pourriez-vous reformuler ?",
        "farewell": "Merci de nous avoir contactés ! Bonne journée !",
        "anything_else": "Y a-t-il autre chose que je puisse faire pour vous ?",
    },
}


def get_template(key: str, language: str = "en", **kwargs) -> str:
    """Get a response template with variable substitution."""
    lang_templates = TEMPLATES.get(language, TEMPLATES["en"])
    template = lang_templates.get(key, TEMPLATES["en"].get(key, key))
    try:
        return template.format(**kwargs)
    except (KeyError, IndexError):
        return template


# ---------------------------------------------------------------------------
# Flow definitions
# ---------------------------------------------------------------------------

# Simulated product catalog
PRODUCTS = {
    "running_shoes": [
        {"name": "SpeedRunner Pro", "price": "$89.99", "rating": 4.7, "reviews": 1240},
        {"name": "TrailBlazer X", "price": "$74.99", "rating": 4.5, "reviews": 890},
        {"name": "CloudStep Lite", "price": "$59.99", "rating": 4.3, "reviews": 2100},
    ],
    "electronics": [
        {"name": "UltraBook Pro 15", "price": "$1,299", "rating": 4.8, "reviews": 560},
        {"name": "WorkStation X1", "price": "$1,799", "rating": 4.6, "reviews": 340},
        {"name": "TabletAir 11", "price": "$499", "rating": 4.4, "reviews": 1800},
    ],
    "gifts": [
        {"name": "Garden-to-Table Gift Box", "price": "$49.99", "rating": 4.8, "reviews": 420},
        {"name": "Herb Garden Starter Kit", "price": "$34.99", "rating": 4.6, "reviews": 750},
        {"name": "Premium Kitchen Tool Set", "price": "$47.99", "rating": 4.5, "reviews": 310},
    ],
}


class FlowEngine:
    """Manages conversation flow execution and state transitions."""

    def __init__(self):
        self.flows = {
            "greeting": self._flow_greeting,
            "product_search": self._flow_product_search,
            "order_status": self._flow_order_status,
            "refund_request": self._flow_refund,
            "cancellation": self._flow_cancellation,
            "complaint": self._flow_complaint,
            "agent_request": self._flow_agent_request,
            "farewell": self._flow_farewell,
        }

    def process(self, ctx: ConversationContext, user_text: str,
                intent: str, confidence: float) -> str:
        """Process user input and return bot response."""
        ctx.add_turn("user", user_text, intent, confidence)

        # Track low confidence for escalation
        if confidence < 0.4:
            ctx.consecutive_low_confidence += 1
        else:
            ctx.consecutive_low_confidence = 0

        # Auto-escalate after 3 consecutive low confidence turns
        if ctx.consecutive_low_confidence >= 3:
            return self._escalate(ctx, "consecutive_low_confidence")

        # Route to flow
        flow_fn = self.flows.get(intent, self._flow_fallback)

        # If we're mid-flow, continue current flow
        if ctx.flow_name and ctx.state == FlowState.AWAITING_INPUT:
            flow_fn = self.flows.get(ctx.flow_name, flow_fn)

        response = flow_fn(ctx, user_text, intent, confidence)
        ctx.add_turn("bot", response, intent, confidence)
        return response

    # ---- Flow implementations ----

    def _flow_greeting(self, ctx: ConversationContext, text: str,
                       intent: str, confidence: float) -> str:
        ctx.flow_name = "greeting"
        ctx.state = FlowState.COMPLETE
        ctx.track_conversion("session_start")
        return get_template("greeting", ctx.language)

    def _flow_product_search(self, ctx: ConversationContext, text: str,
                             intent: str, confidence: float) -> str:
        ctx.flow_name = "product_search"
        text_lower = text.lower()

        if ctx.step == "init" or ctx.step == "search":
            ctx.step = "showing_results"
            ctx.state = FlowState.AWAITING_INPUT
            ctx.track_conversion("product_search_initiated")

            # Simple category detection
            category = "gifts"  # default
            if any(w in text_lower for w in ["shoe", "running", "sneaker", "footwear"]):
                category = "running_shoes"
            elif any(w in text_lower for w in ["laptop", "computer", "electronic", "tech", "tablet"]):
                category = "electronics"
            elif any(w in text_lower for w in ["gift", "present", "birthday"]):
                category = "gifts"

            products = PRODUCTS.get(category, PRODUCTS["gifts"])
            ctx.collected["category"] = category
            ctx.collected["products"] = products

            product_list = "\n".join(
                f"  {i+1}. {p['name']} — {p['price']} ⭐ {p['rating']}/5"
                for i, p in enumerate(products)
            )
            return get_template("product_results", ctx.language, products=product_list)

        elif ctx.step == "showing_results":
            # Check if user wants details or to add to cart
            if any(w in text_lower for w in ["add", "cart", "buy", "yes", "get"]):
                ctx.track_conversion("add_to_cart")
                ctx.state = FlowState.COMPLETE
                products = ctx.collected.get("products", [])
                product = products[0] if products else {"name": "Selected item", "price": "$0"}
                return get_template("add_to_cart", ctx.language,
                                    product=product["name"], total=product["price"])

            elif any(w in text_lower for w in ["detail", "more", "tell", "about", "1", "2", "3"]):
                products = ctx.collected.get("products", [])
                # Pick product by number
                idx = 0
                for i, num in enumerate(["1", "2", "3"]):
                    if num in text:
                        idx = i
                        break

                if idx < len(products):
                    p = products[idx]
                    return get_template("product_detail", ctx.language,
                                        name=p["name"], price=p["price"],
                                        description="High-quality product with premium features.",
                                        rating=p["rating"], reviews=p["reviews"],
                                        availability="In stock — ships within 24 hours.")
                return get_template("product_results", ctx.language, products="")

        return get_template("anything_else", ctx.language)

    def _flow_order_status(self, ctx: ConversationContext, text: str,
                           intent: str, confidence: float) -> str:
        ctx.flow_name = "order_status"

        if "order_number" not in ctx.collected:
            # Check if order number is in the text
            import re
            match = re.search(r'ORD[-#]?\s*(\d{4,6})', text, re.IGNORECASE)
            if match:
                order_id = f"ORD-{match.group(1)}"
                ctx.collected["order_number"] = order_id
                ctx.state = FlowState.COMPLETE
                ctx.track_conversion("order_lookup")
                return get_template("order_found", ctx.language,
                                    order_id=order_id,
                                    date="March 14, 2026",
                                    status="shipped",
                                    details="Expected delivery: March 19. Tracking: TRK-882941")
            else:
                ctx.state = FlowState.AWAITING_INPUT
                ctx.step = "ask_order"
                return get_template("ask_order_number", ctx.language)
        else:
            ctx.state = FlowState.COMPLETE
            return get_template("order_found", ctx.language,
                                order_id=ctx.collected["order_number"],
                                date="March 14, 2026",
                                status="shipped",
                                details="Expected delivery: March 19.")

    def _flow_refund(self, ctx: ConversationContext, text: str,
                     intent: str, confidence: float) -> str:
        ctx.flow_name = "refund_request"

        if ctx.step == "init":
            ctx.step = "ask_order"
            ctx.state = FlowState.AWAITING_INPUT
            empathy = get_template("refund_empathy", ctx.language)
            ask = get_template("refund_ask_order", ctx.language)
            return f"{empathy}\n{ask}"

        elif ctx.step == "ask_order":
            import re
            match = re.search(r'ORD[-#]?\s*(\d{4,6})', text, re.IGNORECASE)
            if match:
                order_id = f"ORD-{match.group(1)}"
                ctx.collected["order_number"] = order_id
                ctx.state = FlowState.COMPLETE
                ctx.track_conversion("refund_initiated")
                return get_template("refund_processing", ctx.language, order_id=order_id)
            else:
                return get_template("ask_order_number", ctx.language)

        return get_template("anything_else", ctx.language)

    def _flow_cancellation(self, ctx: ConversationContext, text: str,
                           intent: str, confidence: float) -> str:
        ctx.flow_name = "cancellation"
        text_lower = text.lower()

        if ctx.step == "init":
            # A/B variant routing
            if ctx.variant == "cancel_direct":
                ctx.step = "confirm"
                ctx.state = FlowState.AWAITING_INPUT
                return get_template("cancel_direct", ctx.language,
                                    benefits="free shipping, 10% off all orders, and early sale access")
            else:  # cancel_empathetic
                ctx.step = "ask_reason"
                ctx.state = FlowState.AWAITING_INPUT
                return get_template("cancel_empathetic", ctx.language)

        elif ctx.step == "ask_reason":
            ctx.collected["cancel_reason"] = text
            ctx.step = "offer"
            ctx.state = FlowState.AWAITING_INPUT

            # Personalize offer based on reason
            offer = "50% off your next 3 months"
            if any(w in text_lower for w in ["expensive", "price", "cost", "money"]):
                offer = "50% off for the next 3 months"
            elif any(w in text_lower for w in ["use", "don't use", "never", "barely"]):
                offer = "a free upgrade to our Premium Plus tier for 2 months"

            return get_template("cancel_offer", ctx.language, offer=offer)

        elif ctx.step == "confirm" or ctx.step == "offer":
            if any(w in text_lower for w in ["yes", "cancel", "proceed", "go ahead", "do it"]):
                ctx.state = FlowState.COMPLETE
                ctx.track_conversion("cancellation_completed")
                return get_template("cancel_confirmed", ctx.language,
                                    plan="Premium", end_date="May 15, 2026")
            elif any(w in text_lower for w in ["no", "keep", "stay", "deal", "offer", "sure", "okay", "accept"]):
                ctx.state = FlowState.COMPLETE
                ctx.track_conversion("retention_success")
                return get_template("cancel_retained", ctx.language,
                                    offer="the 50% discount")
            else:
                return "Would you like to proceed with the cancellation, or would you like to keep your subscription with the offer?"

        return get_template("anything_else", ctx.language)

    def _flow_complaint(self, ctx: ConversationContext, text: str,
                        intent: str, confidence: float) -> str:
        ctx.flow_name = "complaint"
        ctx.track_conversion("complaint_received")
        return self._escalate(ctx, "customer_complaint")

    def _flow_agent_request(self, ctx: ConversationContext, text: str,
                            intent: str, confidence: float) -> str:
        return self._escalate(ctx, "customer_requested")

    def _flow_farewell(self, ctx: ConversationContext, text: str,
                       intent: str, confidence: float) -> str:
        ctx.flow_name = "farewell"
        ctx.state = FlowState.COMPLETE
        ctx.track_conversion("session_complete")
        return get_template("farewell", ctx.language)

    def _flow_fallback(self, ctx: ConversationContext, text: str,
                       intent: str, confidence: float) -> str:
        return get_template("fallback", ctx.language)

    def _escalate(self, ctx: ConversationContext, reason: str) -> str:
        ctx.state = FlowState.ESCALATED
        ctx.escalation_reason = reason
        ctx.track_conversion("escalation")
        ref = f"ESC-{random.randint(1000, 9999)}"
        return get_template("escalate", ctx.language, ref=ref)
