# ConvoCommerce 🛒💬

**A production-ready e-commerce chatbot framework with A/B testable conversation flows, multi-language support, and built-in conversion analytics.**

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## Overview

ConvoCommerce is a conversation design framework purpose-built for e-commerce customer journeys. It demonstrates how to design, implement, and measure chatbot flows that balance customer satisfaction with business conversion goals.

Unlike generic chatbot frameworks, ConvoCommerce is built around **measurable outcomes**: every flow is instrumented with conversion tracking, and conversation paths can be A/B tested to optimize for engagement, resolution, and sales.

### Key Features

- **Flow-Based Conversation Engine**: Design multi-step conversational flows with branching logic
- **A/B Testing Built-in**: Route users to different flow variants and compare conversion rates
- **Intent Classification**: Lightweight NLP-based intent matching with confidence scoring
- **Multi-Language Support**: Template-based localization system for global deployment
- **Conversion Funnel Tracking**: Track users through awareness → consideration → conversion
- **Fallback & Escalation Logic**: Configurable thresholds for agent handoff
- **Conversation Analytics Dashboard**: Real-time metrics on flow performance
- **QA Testing Suite**: Automated regression testing for conversation flows

## Architecture

```
User Message
     │
     ▼
┌──────────────┐
│ Intent        │  ← NLP classification + keyword matching
│ Classifier    │
└──────┬───────┘
       │
  ┌────▼─────┐
  │ A/B Router│  ← Assigns user to flow variant
  └────┬─────┘
       │
  ┌────▼────────────┐
  │ Flow Engine      │  ← State machine for multi-step flows
  │ ├─ Greeting      │
  │ ├─ Product Reco  │
  │ ├─ Support       │
  │ ├─ Checkout Assist│
  │ └─ Retention     │
  └────┬────────────┘
       │
  ┌────▼────────────┐
  │ Response Builder │  ← Templates + personalization + i18n
  └────┬────────────┘
       │
  ┌────▼────────────┐
  │ Analytics Logger │  ← Conversion events, funnel tracking
  └─────────────────┘
```

## Quick Start

```bash
git clone https://github.com/yourusername/convo-commerce.git
cd convo-commerce
pip install -r requirements.txt

# Run the interactive chatbot demo
python chatbot.py --mode interactive

# Run A/B test simulation
python chatbot.py --mode ab_test --sessions 200

# Run QA regression tests
python qa_tests.py
```

## Conversation Flows

### 1. Product Discovery Flow
```
User: "I need running shoes"
  → [Intent: product_search]
  → Bot: "What's your budget range?"
  → User: "Under $100"
  → Bot: Shows 3 personalized options with ratings
  → User: "Tell me about option 2"
  → Bot: Detailed product info + "Add to cart?"
  → [CONVERSION EVENT: add_to_cart]
```

### 2. Support Resolution Flow
```
User: "My order is late"
  → [Intent: order_issue]
  → Bot: Asks for order number
  → Bot: Provides tracking + ETA
  → Bot: "Would you like a shipping credit?"
  → [RESOLUTION EVENT: issue_resolved]
```

### 3. Retention Flow (A/B Tested)
```
Variant A (Direct):
  User: "Cancel my subscription"
  → Bot: "I'll process that. Before I do, here's what you'll lose: [benefits]"
  → Bot: "Proceed with cancellation?"

Variant B (Empathetic):
  User: "Cancel my subscription"  
  → Bot: "I'm sorry to hear that. Can I ask what's not working for you?"
  → [Captures feedback]
  → Bot: "Based on your feedback, would [specific offer] help?"
  → Bot: "If not, I'll cancel right away — no pressure."
```

## A/B Testing Results (Sample)

```
╔═══════════════════════════════════════════════════════╗
║           Retention Flow — A/B Test Results           ║
╠═══════════════════════════════════════════════════════╣
║                                                       ║
║ Variant A (Direct)          Variant B (Empathetic)    ║
║ ─────────────────           ──────────────────────    ║
║ Sessions:    102            Sessions:    98           ║
║ Retained:    18%            Retained:    34%  ★       ║
║ Cancelled:   82%            Cancelled:   66%          ║
║ Avg Turns:   3.2            Avg Turns:   5.8          ║
║ Satisfaction: 6.1           Satisfaction: 7.9  ★      ║
║                                                       ║
║ Winner: Variant B (+16% retention, +1.8 satisfaction) ║
╚═══════════════════════════════════════════════════════╝
```

## Multi-Language Support

```python
# templates/en.yaml
greeting: "Hi! Welcome to ShopEase. How can I help?"
ask_order_number: "Could you share your order number?"

# templates/es.yaml  
greeting: "¡Hola! Bienvenido a ShopEase. ¿Cómo puedo ayudarte?"
ask_order_number: "¿Podrías compartir tu número de pedido?"

# templates/fr.yaml
greeting: "Bonjour ! Bienvenue chez ShopEase. Comment puis-je vous aider ?"
ask_order_number: "Pourriez-vous me donner votre numéro de commande ?"
```

## QA Testing

```bash
$ python qa_tests.py

Running QA Test Suite...
✓ test_greeting_flow              PASS
✓ test_product_search_flow        PASS
✓ test_order_tracking_flow        PASS
✓ test_refund_flow                PASS
✓ test_fallback_handling          PASS
✓ test_language_detection         PASS
✓ test_escalation_trigger         PASS
✓ test_retention_flow_a           PASS
✓ test_retention_flow_b           PASS
✓ test_edge_case_empty_input      PASS
✓ test_edge_case_profanity        PASS
✓ test_conversion_tracking        PASS

12/12 tests passed ✓
```

## Project Structure

```
convo-commerce/
├── chatbot.py              # Main chatbot engine + A/B testing
├── intent_classifier.py    # NLP intent classification
├── flow_engine.py          # Conversation flow state machine
├── analytics.py            # Conversion tracking + reporting
├── qa_tests.py             # Automated QA test suite
├── requirements.txt
├── templates/
│   ├── en.yaml             # English templates
│   ├── es.yaml             # Spanish templates
│   └── fr.yaml             # French templates
├── data/
│   └── products.json       # Sample product catalog
└── outputs/
    └── ab_test_results.json
```

## License

MIT License
