"""
chatbot.py
Main chatbot engine with interactive mode and A/B test simulation.

Usage:
    python chatbot.py --mode interactive
    python chatbot.py --mode ab_test --sessions 200
"""

import argparse
import random
import uuid

from intent_classifier import IntentClassifier, detect_language
from flow_engine import FlowEngine, ConversationContext, FlowState
from analytics import AnalyticsTracker


class ConvoCommerceBot:
    """E-commerce chatbot with conversation flow management and analytics."""

    def __init__(self):
        self.classifier = IntentClassifier()
        self.flow_engine = FlowEngine()
        self.analytics = AnalyticsTracker()
        self.active_sessions = {}

    def start_session(self, session_id: str = None, variant: str = "default",
                      language: str = "en") -> str:
        """Start a new conversation session."""
        sid = session_id or str(uuid.uuid4())[:8]
        ctx = ConversationContext(
            session_id=sid,
            variant=variant,
            language=language,
        )
        self.active_sessions[sid] = ctx

        # Send greeting
        response = self.flow_engine.process(ctx, "", "greeting", 1.0)
        return response

    def handle_message(self, session_id: str, user_text: str) -> str:
        """Process a user message and return bot response."""
        ctx = self.active_sessions.get(session_id)
        if not ctx:
            return "Session not found. Please start a new conversation."

        # Detect language if not set
        if ctx.turn_count <= 2:
            detected_lang = detect_language(user_text)
            if detected_lang != "en":
                ctx.language = detected_lang

        # Classify intent
        intent_match = self.classifier.classify(user_text)

        # Merge entities
        ctx.collected.update(intent_match.entities)

        # Determine which intent to use
        # If mid-flow and intent is not a flow-breaker, continue current flow
        flow_breakers = {"agent_request", "farewell", "complaint"}
        if ctx.state == FlowState.AWAITING_INPUT and intent_match.intent not in flow_breakers:
            active_intent = ctx.flow_name
            confidence = max(intent_match.confidence, 0.5)
        else:
            active_intent = intent_match.intent
            confidence = intent_match.confidence
            ctx.step = "init"  # Reset step for new flow

        response = self.flow_engine.process(ctx, user_text, active_intent, confidence)
        return response

    def end_session(self, session_id: str):
        """End a session and record analytics."""
        ctx = self.active_sessions.pop(session_id, None)
        if ctx:
            self.analytics.record_session(ctx)


def run_interactive(bot: ConvoCommerceBot):
    """Run chatbot in interactive terminal mode."""
    print("=" * 60)
    print("  ConvoCommerce — Interactive Chatbot Demo")
    print("  Type 'quit' to exit, 'new' for a new session")
    print("=" * 60)

    session_id = "interactive"
    greeting = bot.start_session(session_id)
    print(f"\n🤖 Bot: {greeting}\n")

    while True:
        user_input = input("👤 You: ").strip()

        if user_input.lower() == "quit":
            bot.end_session(session_id)
            print("\n👋 Thanks for trying ConvoCommerce!")
            break

        if user_input.lower() == "new":
            bot.end_session(session_id)
            session_id = f"interactive_{random.randint(1000, 9999)}"
            greeting = bot.start_session(session_id)
            print(f"\n🤖 Bot: {greeting}\n")
            continue

        if not user_input:
            continue

        response = bot.handle_message(session_id, user_input)
        print(f"\n🤖 Bot: {response}\n")

        # Check if conversation is done
        ctx = bot.active_sessions.get(session_id)
        if ctx and ctx.state in (FlowState.COMPLETE, FlowState.ESCALATED):
            print("  [Session ended. Type 'new' for a new conversation or 'quit' to exit]\n")
            bot.end_session(session_id)


def run_ab_test(bot: ConvoCommerceBot, num_sessions: int = 200):
    """Simulate A/B test with scripted user scenarios."""
    print("=" * 60)
    print(f"  ConvoCommerce — A/B Test Simulation ({num_sessions} sessions)")
    print("=" * 60)

    # Define scripted scenarios
    scenarios = [
        # Cancellation scenarios (A/B tested)
        {
            "flow": "cancellation",
            "messages": [
                "I want to cancel my subscription",
                "It's too expensive for what I get",
                "{decision}",  # Will be replaced
            ],
            "weight": 0.3,
        },
        # Product search (not A/B tested)
        {
            "flow": "product_search",
            "messages": [
                "I'm looking for running shoes under $100",
                "Tell me about option 2",
                "Add it to my cart",
            ],
            "weight": 0.25,
        },
        # Order tracking
        {
            "flow": "order_status",
            "messages": [
                "Where is my order ORD-12345?",
            ],
            "weight": 0.2,
        },
        # Refund
        {
            "flow": "refund_request",
            "messages": [
                "I want a refund for a broken item",
                "Order ORD-54321",
            ],
            "weight": 0.15,
        },
        # Direct agent request
        {
            "flow": "agent_request",
            "messages": [
                "Let me talk to a real person",
            ],
            "weight": 0.1,
        },
    ]

    variants = ["cancel_direct", "cancel_empathetic"]

    for i in range(num_sessions):
        # Pick scenario based on weight
        weights = [s["weight"] for s in scenarios]
        scenario = random.choices(scenarios, weights=weights, k=1)[0]

        # Assign variant
        variant = random.choice(variants)
        session_id = f"sim_{i:04d}"

        bot.start_session(session_id, variant=variant)

        for msg in scenario["messages"]:
            # Handle dynamic decisions
            if msg == "{decision}":
                # Simulate user decisions based on variant
                if variant == "cancel_empathetic":
                    msg = random.choice([
                        "Okay I'll take the offer",
                        "No thanks, just cancel it",
                        "Sure, that sounds good",
                        "Cancel it please",
                    ])
                else:
                    msg = random.choice([
                        "Yes, cancel it",
                        "Actually, never mind. I'll keep it.",
                        "Go ahead and cancel",
                        "Hmm, okay I'll stay",
                    ])

            bot.handle_message(session_id, msg)

        bot.end_session(session_id)

    # Generate report
    print(f"\n✓ Simulated {num_sessions} sessions\n")
    report = bot.analytics.generate_report("outputs")

    # Print summary
    ab_results = bot.analytics.analyze_ab_test("cancellation")
    if ab_results:
        print("\n" + "=" * 60)
        print("A/B TEST RESULTS — CANCELLATION FLOW")
        print("=" * 60)
        for name, result in ab_results.items():
            print(f"\n  Variant: {name}")
            print(f"    Sessions:       {result.total_sessions}")
            print(f"    Retention Rate: {result.retention_rate}%")
            print(f"    Completion:     {result.completion_rate}%")
            print(f"    Avg Turns:      {result.avg_turns}")
        print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="ConvoCommerce Chatbot")
    parser.add_argument("--mode", "-m", default="interactive",
                        choices=["interactive", "ab_test"],
                        help="Run mode: interactive or ab_test")
    parser.add_argument("--sessions", "-n", type=int, default=200,
                        help="Number of sessions for A/B test")
    args = parser.parse_args()

    bot = ConvoCommerceBot()

    if args.mode == "interactive":
        run_interactive(bot)
    elif args.mode == "ab_test":
        run_ab_test(bot, args.sessions)


if __name__ == "__main__":
    main()
