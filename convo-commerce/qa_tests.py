"""
qa_tests.py
Automated QA testing suite for ConvoCommerce chatbot flows.
Tests functional correctness, edge cases, and regression scenarios.

Usage:
    python qa_tests.py
"""

import sys
from typing import List, Tuple

from intent_classifier import IntentClassifier, detect_language
from flow_engine import FlowEngine, ConversationContext, FlowState


class TestResult:
    def __init__(self, name: str, passed: bool, details: str = ""):
        self.name = name
        self.passed = passed
        self.details = details


class QATestSuite:
    """Automated QA tests for chatbot flows."""

    def __init__(self):
        self.classifier = IntentClassifier()
        self.flow_engine = FlowEngine()
        self.results: List[TestResult] = []

    def assert_intent(self, text: str, expected_intent: str,
                      min_confidence: float = 0.3) -> bool:
        """Assert that a text classifies to the expected intent."""
        match = self.classifier.classify(text)
        return (match.intent == expected_intent and
                match.confidence >= min_confidence)

    def simulate_conversation(self, messages: List[str],
                              variant: str = "default") -> ConversationContext:
        """Simulate a conversation and return the context."""
        ctx = ConversationContext(session_id="test", variant=variant)

        # Greeting
        self.flow_engine.process(ctx, "", "greeting", 1.0)

        for msg in messages:
            intent_match = self.classifier.classify(msg)
            ctx.collected.update(intent_match.entities)

            if ctx.state == FlowState.AWAITING_INPUT:
                active_intent = ctx.flow_name
            else:
                active_intent = intent_match.intent
                ctx.step = "init"

            self.flow_engine.process(ctx, msg, active_intent, intent_match.confidence)

        return ctx

    # ---- Test cases ----

    def test_greeting_flow(self):
        """Test that greeting is handled correctly."""
        ctx = self.simulate_conversation([])
        bot_response = ctx.history[-1]["text"]
        passed = "welcome" in bot_response.lower() or "help" in bot_response.lower()
        self.results.append(TestResult(
            "test_greeting_flow", passed,
            f"Response: {bot_response[:80]}"
        ))

    def test_product_search_flow(self):
        """Test product search returns results."""
        ctx = self.simulate_conversation([
            "I'm looking for running shoes",
        ])
        bot_msgs = [h["text"] for h in ctx.history if h["role"] == "bot"]
        last_bot = bot_msgs[-1]
        passed = any(kw in last_bot.lower() for kw in ["option", "pick", "1.", "price", "$"])
        self.results.append(TestResult(
            "test_product_search_flow", passed,
            f"Products shown: {'yes' if passed else 'no'}"
        ))

    def test_order_tracking_flow(self):
        """Test order tracking with order number."""
        ctx = self.simulate_conversation([
            "Where is my order ORD-29481?",
        ])
        bot_msgs = [h["text"] for h in ctx.history if h["role"] == "bot"]
        last_bot = bot_msgs[-1]
        passed = "ORD-29481" in last_bot or "order" in last_bot.lower()
        self.results.append(TestResult(
            "test_order_tracking_flow", passed,
            f"Order referenced: {'yes' if passed else 'no'}"
        ))

    def test_refund_flow(self):
        """Test refund request flow."""
        ctx = self.simulate_conversation([
            "I want a refund for a broken item",
            "ORD-54321",
        ])
        has_empathy = any("sorry" in h["text"].lower() for h in ctx.history if h["role"] == "bot")
        has_refund = any("refund" in h["text"].lower() for h in ctx.history if h["role"] == "bot")
        passed = has_empathy and has_refund
        self.results.append(TestResult(
            "test_refund_flow", passed,
            f"Empathy: {has_empathy}, Refund mentioned: {has_refund}"
        ))

    def test_fallback_handling(self):
        """Test that gibberish triggers fallback."""
        intent = self.classifier.classify("asdfghjkl xyzzy blorp")
        passed = intent.intent == "unknown" or intent.confidence < 0.3
        self.results.append(TestResult(
            "test_fallback_handling", passed,
            f"Intent: {intent.intent}, Confidence: {intent.confidence}"
        ))

    def test_language_detection(self):
        """Test language detection for non-English input."""
        tests = [
            ("Hello, how are you?", "en"),
            ("Bonjour, comment ça va?", "fr"),
            ("Hola, necesito ayuda", "es"),
        ]
        all_passed = True
        details = []
        for text, expected_lang in tests:
            detected = detect_language(text)
            if detected != expected_lang:
                all_passed = False
                details.append(f"FAIL: '{text}' → {detected} (expected {expected_lang})")
            else:
                details.append(f"OK: '{text}' → {detected}")

        self.results.append(TestResult(
            "test_language_detection", all_passed,
            "; ".join(details)
        ))

    def test_escalation_trigger(self):
        """Test that complaints trigger escalation."""
        ctx = self.simulate_conversation([
            "This is terrible, your service is the worst!",
        ])
        passed = ctx.state == FlowState.ESCALATED
        self.results.append(TestResult(
            "test_escalation_trigger", passed,
            f"State: {ctx.state.value}"
        ))

    def test_retention_flow_a(self):
        """Test cancellation flow variant A (direct)."""
        ctx = self.simulate_conversation([
            "Cancel my subscription",
            "No, I'll keep it",
        ], variant="cancel_direct")
        has_benefits = any("benefit" in h["text"].lower() or "shipping" in h["text"].lower()
                          for h in ctx.history if h["role"] == "bot")
        passed = has_benefits or ctx.flow_name == "cancellation"
        self.results.append(TestResult(
            "test_retention_flow_a", passed,
            f"Benefits shown: {has_benefits}, Flow: {ctx.flow_name}"
        ))

    def test_retention_flow_b(self):
        """Test cancellation flow variant B (empathetic)."""
        ctx = self.simulate_conversation([
            "I want to cancel my subscription",
            "It's too expensive",
            "Sure, I'll take the offer",
        ], variant="cancel_empathetic")
        asked_reason = any("ask" in h["text"].lower() or "working" in h["text"].lower()
                          for h in ctx.history if h["role"] == "bot")
        passed = ctx.flow_name == "cancellation"
        self.results.append(TestResult(
            "test_retention_flow_b", passed,
            f"Asked reason: {asked_reason}, Flow: {ctx.flow_name}"
        ))

    def test_edge_case_empty_input(self):
        """Test handling of empty/whitespace input."""
        ctx = ConversationContext(session_id="test_empty")
        self.flow_engine.process(ctx, "", "greeting", 1.0)
        response = self.flow_engine.process(ctx, "   ", "unknown", 0.0)
        passed = len(response) > 0  # Should not crash
        self.results.append(TestResult(
            "test_edge_case_empty_input", passed,
            f"Response length: {len(response)}"
        ))

    def test_edge_case_profanity(self):
        """Test that profanity/angry input doesn't break the bot."""
        angry_inputs = [
            "This is GARBAGE!!!",
            "Your bot is completely USELESS",
            "WORST SERVICE EVER!!!",
        ]
        all_passed = True
        for msg in angry_inputs:
            ctx = self.simulate_conversation([msg])
            if not ctx.history:
                all_passed = False

        self.results.append(TestResult(
            "test_edge_case_profanity", all_passed,
            "All angry inputs handled without crash"
        ))

    def test_conversion_tracking(self):
        """Test that conversion events are properly tracked."""
        ctx = self.simulate_conversation([
            "I need running shoes",
            "Add option 1 to cart",
        ])
        has_events = len(ctx.conversion_events) > 0
        has_search = "product_search_initiated" in ctx.conversion_events
        passed = has_events
        self.results.append(TestResult(
            "test_conversion_tracking", passed,
            f"Events: {ctx.conversion_events}"
        ))

    def test_entity_extraction(self):
        """Test that entities are extracted from user messages."""
        match = self.classifier.classify("My order ORD-45678 was damaged")
        has_order = "order_number" in match.entities
        passed = has_order
        self.results.append(TestResult(
            "test_entity_extraction", passed,
            f"Entities: {match.entities}"
        ))

    def test_multi_intent_classification(self):
        """Test that top-N classification returns multiple intents."""
        results = self.classifier.classify_top_n("I want a refund and to cancel my account", n=3)
        intents = [r.intent for r in results]
        has_multiple = len(results) >= 2
        passed = has_multiple
        self.results.append(TestResult(
            "test_multi_intent_classification", passed,
            f"Top intents: {intents}"
        ))

    # ---- Runner ----

    def run_all(self):
        """Run all tests and print results."""
        tests = [
            self.test_greeting_flow,
            self.test_product_search_flow,
            self.test_order_tracking_flow,
            self.test_refund_flow,
            self.test_fallback_handling,
            self.test_language_detection,
            self.test_escalation_trigger,
            self.test_retention_flow_a,
            self.test_retention_flow_b,
            self.test_edge_case_empty_input,
            self.test_edge_case_profanity,
            self.test_conversion_tracking,
            self.test_entity_extraction,
            self.test_multi_intent_classification,
        ]

        print("=" * 60)
        print("  ConvoCommerce — QA Test Suite")
        print("=" * 60)
        print(f"\nRunning {len(tests)} tests...\n")

        for test_fn in tests:
            try:
                test_fn()
            except Exception as e:
                self.results.append(TestResult(
                    test_fn.__name__, False,
                    f"EXCEPTION: {str(e)}"
                ))

        # Print results
        passed = 0
        failed = 0
        for result in self.results:
            status = "✓ PASS" if result.passed else "✗ FAIL"
            icon = "✓" if result.passed else "✗"
            color_status = status
            print(f"  {icon} {result.name:40s} {color_status}")
            if not result.passed:
                print(f"    → {result.details}")
                failed += 1
            else:
                passed += 1

        print(f"\n{'=' * 60}")
        print(f"  {passed}/{len(self.results)} tests passed", end="")
        if failed > 0:
            print(f" ({failed} failed)")
        else:
            print(" ✓")
        print(f"{'=' * 60}")

        return failed == 0


if __name__ == "__main__":
    suite = QATestSuite()
    success = suite.run_all()
    sys.exit(0 if success else 1)
