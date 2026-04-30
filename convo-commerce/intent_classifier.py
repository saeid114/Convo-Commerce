"""
intent_classifier.py
Lightweight intent classification using keyword matching and TF-IDF similarity.
Designed for e-commerce chatbot flows.
"""

import re
from typing import List, Tuple, Optional
from dataclasses import dataclass
from collections import Counter
import math


@dataclass
class IntentMatch:
    """Result of intent classification."""
    intent: str
    confidence: float
    matched_keywords: List[str]
    entities: dict  # Extracted entities (order numbers, amounts, etc.)


# Intent definitions with weighted keywords and patterns
INTENT_DEFINITIONS = {
    "greeting": {
        "keywords": ["hello", "hi", "hey", "good morning", "good afternoon", "howdy", "sup"],
        "patterns": [r"^(hi|hey|hello|good\s+(morning|afternoon|evening))"],
        "weight": 1.0,
    },
    "product_search": {
        "keywords": ["looking for", "need", "want", "buy", "shop", "find", "search",
                     "recommend", "suggestion", "gift", "birthday", "present"],
        "patterns": [r"(looking|searching)\s+for", r"i\s+need\s+a?", r"show\s+me"],
        "weight": 1.2,
    },
    "order_status": {
        "keywords": ["order", "tracking", "where", "status", "shipped", "delivery",
                     "arrived", "package", "when", "shipping"],
        "patterns": [r"(where|when).*(order|package|stuff)", r"order\s*(status|track)",
                     r"ORD-\d+"],
        "weight": 1.3,
    },
    "refund_request": {
        "keywords": ["refund", "money back", "return", "broken", "damaged", "defective",
                     "wrong item", "exchange", "credit"],
        "patterns": [r"(want|need|get)\s+(a\s+)?refund", r"money\s+back",
                     r"(broken|damaged|defective)"],
        "weight": 1.4,
    },
    "complaint": {
        "keywords": ["complaint", "terrible", "awful", "worst", "angry", "frustrated",
                     "useless", "ridiculous", "unacceptable", "again", "third time"],
        "patterns": [r"(terrible|awful|worst|useless)\s+(service|experience|bot)",
                     r"(\d+)\s*(time|attempt)"],
        "weight": 1.5,
    },
    "cancellation": {
        "keywords": ["cancel", "subscription", "membership", "unsubscribe", "stop",
                     "terminate", "end", "quit"],
        "patterns": [r"cancel\s+(my\s+)?(subscription|membership|premium|account)",
                     r"want\s+to\s+(cancel|stop|end)"],
        "weight": 1.3,
    },
    "billing": {
        "keywords": ["charge", "bill", "payment", "invoice", "price", "cost",
                     "charged twice", "double charge", "overcharged"],
        "patterns": [r"charged\s+(twice|double|again)", r"(wrong|extra)\s+charge"],
        "weight": 1.4,
    },
    "account_help": {
        "keywords": ["account", "password", "login", "sign in", "profile", "settings",
                     "email", "address", "payment method", "update"],
        "patterns": [r"(change|update|reset)\s+(my\s+)?(password|email|address|payment)",
                     r"can't\s+(login|sign\s+in|access)"],
        "weight": 1.1,
    },
    "shipping_info": {
        "keywords": ["shipping", "deliver", "ship", "international", "free shipping",
                     "express", "standard", "customs", "country"],
        "patterns": [r"(ship|deliver)\s+to\s+\w+", r"(shipping|delivery)\s+(option|cost|time)"],
        "weight": 1.0,
    },
    "product_comparison": {
        "keywords": ["compare", "difference", "versus", "vs", "better", "which one",
                     "pros and cons", "between"],
        "patterns": [r"(difference|compare)\s+(between|the)", r"\w+\s+vs\.?\s+\w+"],
        "weight": 1.1,
    },
    "promotions": {
        "keywords": ["sale", "discount", "coupon", "promo", "deal", "offer",
                     "promotion", "code", "percent off"],
        "patterns": [r"(any|current)\s+(sale|discount|deal|promo)", r"coupon\s+code"],
        "weight": 1.0,
    },
    "agent_request": {
        "keywords": ["agent", "human", "person", "representative", "talk to someone",
                     "real person", "manager", "supervisor"],
        "patterns": [r"(talk|speak)\s+to\s+(a\s+)?(human|agent|person|someone)",
                     r"transfer\s+me"],
        "weight": 1.5,
    },
    "farewell": {
        "keywords": ["bye", "goodbye", "thanks", "thank you", "that's all", "done",
                     "no more", "nothing else"],
        "patterns": [r"^(bye|goodbye|thanks|thank\s+you)", r"that'?s?\s+(all|it)"],
        "weight": 0.8,
    },
}

# Entity extraction patterns
ENTITY_PATTERNS = {
    "order_number": r"(?:ORD[-#]?\s*\d{4,6}|order\s*#?\s*\d{4,6})",
    "email": r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}",
    "phone": r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b",
    "price": r"\$\d+(?:\.\d{2})?",
    "amount": r"\b\d+(?:\.\d{2})?\b",
}


class IntentClassifier:
    """Classify user messages into intents with confidence scores."""

    def __init__(self, intent_defs: dict = None):
        self.intents = intent_defs or INTENT_DEFINITIONS

    def classify(self, text: str) -> IntentMatch:
        """Classify a user message and return the best matching intent."""
        text_lower = text.lower().strip()
        words = set(re.findall(r'\b\w+\b', text_lower))

        scores = {}

        for intent_name, intent_def in self.intents.items():
            score = 0.0
            matched = []

            # Keyword matching
            keywords = intent_def["keywords"]
            for kw in keywords:
                kw_words = set(kw.lower().split())
                if kw_words.issubset(words) or kw.lower() in text_lower:
                    score += 1.0
                    matched.append(kw)

            # Pattern matching (higher weight)
            for pattern in intent_def.get("patterns", []):
                if re.search(pattern, text_lower):
                    score += 2.0
                    matched.append(f"pattern:{pattern[:30]}")

            # Apply intent weight
            score *= intent_def.get("weight", 1.0)

            # Normalize by number of keywords
            if score > 0:
                max_possible = (len(keywords) + len(intent_def.get("patterns", [])) * 2) * intent_def.get("weight", 1.0)
                normalized = min(score / max(max_possible * 0.3, 1), 1.0)
                scores[intent_name] = (normalized, matched)

        # Extract entities
        entities = self._extract_entities(text)

        if not scores:
            return IntentMatch(
                intent="unknown",
                confidence=0.0,
                matched_keywords=[],
                entities=entities,
            )

        # Get best match
        best_intent = max(scores, key=lambda k: scores[k][0])
        confidence, matched_keywords = scores[best_intent]

        return IntentMatch(
            intent=best_intent,
            confidence=round(min(confidence, 0.99), 2),
            matched_keywords=matched_keywords,
            entities=entities,
        )

    def classify_top_n(self, text: str, n: int = 3) -> List[IntentMatch]:
        """Return top N intent matches."""
        text_lower = text.lower().strip()
        words = set(re.findall(r'\b\w+\b', text_lower))
        entities = self._extract_entities(text)

        results = []
        for intent_name, intent_def in self.intents.items():
            score = 0.0
            matched = []

            for kw in intent_def["keywords"]:
                kw_words = set(kw.lower().split())
                if kw_words.issubset(words) or kw.lower() in text_lower:
                    score += 1.0
                    matched.append(kw)

            for pattern in intent_def.get("patterns", []):
                if re.search(pattern, text_lower):
                    score += 2.0

            score *= intent_def.get("weight", 1.0)

            if score > 0:
                max_possible = (len(intent_def["keywords"]) + len(intent_def.get("patterns", [])) * 2) * intent_def.get("weight", 1.0)
                normalized = min(score / max(max_possible * 0.3, 1), 1.0)
                results.append(IntentMatch(
                    intent=intent_name,
                    confidence=round(min(normalized, 0.99), 2),
                    matched_keywords=matched,
                    entities=entities,
                ))

        results.sort(key=lambda x: x.confidence, reverse=True)
        return results[:n]

    def _extract_entities(self, text: str) -> dict:
        """Extract structured entities from text."""
        entities = {}
        for entity_type, pattern in ENTITY_PATTERNS.items():
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                entities[entity_type] = matches[0] if len(matches) == 1 else matches
        return entities


def detect_language(text: str) -> str:
    """Simple language detection based on common words."""
    lang_markers = {
        "en": {"the", "is", "and", "to", "in", "it", "you", "that", "was", "for", "i", "my", "can", "help", "want", "need"},
        "es": {"el", "la", "de", "en", "que", "es", "un", "por", "los", "del", "las", "hola", "quiero", "necesito"},
        "fr": {"le", "la", "de", "en", "et", "les", "des", "un", "une", "est", "bonjour", "je", "voudrais", "merci"},
        "de": {"der", "die", "und", "in", "den", "von", "das", "ist", "ich", "nicht", "hallo", "bitte"},
        "pt": {"de", "que", "em", "um", "para", "com", "não", "uma", "os", "dos", "olá", "preciso", "obrigado"},
    }

    words = set(re.findall(r'\b\w+\b', text.lower()))
    scores = {}
    for lang, markers in lang_markers.items():
        overlap = len(words & markers)
        scores[lang] = overlap

    if max(scores.values()) == 0:
        return "en"  # default

    return max(scores, key=scores.get)
