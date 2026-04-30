"""
analytics.py
Conversion tracking, A/B test analysis, and performance reporting.
"""

import json
from collections import Counter, defaultdict
from typing import List, Dict
from dataclasses import dataclass, asdict
from pathlib import Path

from flow_engine import ConversationContext


@dataclass
class ABTestResult:
    """Results for a single A/B test variant."""
    variant: str
    total_sessions: int
    conversion_events: Dict[str, int]
    avg_turns: float
    escalation_rate: float
    completion_rate: float
    retention_rate: float  # For cancellation flows


@dataclass
class PerformanceReport:
    """Overall chatbot performance metrics."""
    total_sessions: int
    avg_turns_per_session: float
    intent_distribution: Dict[str, int]
    completion_rate: float
    escalation_rate: float
    top_conversion_events: Dict[str, int]
    flow_performance: Dict[str, Dict]


class AnalyticsTracker:
    """Tracks and analyzes conversation metrics."""

    def __init__(self):
        self.sessions: List[ConversationContext] = []

    def record_session(self, ctx: ConversationContext):
        """Record a completed conversation session."""
        self.sessions.append(ctx)

    def compute_performance(self) -> PerformanceReport:
        """Compute aggregate performance metrics."""
        if not self.sessions:
            return PerformanceReport(0, 0, {}, 0, 0, {}, {})

        total = len(self.sessions)

        # Avg turns
        turns = [s.turn_count for s in self.sessions]
        avg_turns = sum(turns) / len(turns)

        # Intent distribution (from first user message)
        intent_dist = Counter()
        for s in self.sessions:
            user_turns = [h for h in s.history if h["role"] == "user"]
            if user_turns:
                intent_dist[user_turns[0].get("intent", "unknown")] += 1

        # Completion rate
        from flow_engine import FlowState
        completed = sum(1 for s in self.sessions if s.state == FlowState.COMPLETE)
        completion_rate = completed / total * 100

        # Escalation rate
        escalated = sum(1 for s in self.sessions if s.state == FlowState.ESCALATED)
        escalation_rate = escalated / total * 100

        # Conversion events
        all_events = Counter()
        for s in self.sessions:
            for event in s.conversion_events:
                all_events[event] += 1

        # Flow performance
        flow_perf = defaultdict(lambda: {"sessions": 0, "completed": 0, "avg_turns": []})
        for s in self.sessions:
            if s.flow_name:
                fp = flow_perf[s.flow_name]
                fp["sessions"] += 1
                if s.state == FlowState.COMPLETE:
                    fp["completed"] += 1
                fp["avg_turns"].append(s.turn_count)

        flow_summary = {}
        for flow_name, fp in flow_perf.items():
            flow_summary[flow_name] = {
                "sessions": fp["sessions"],
                "completion_rate": round(fp["completed"] / fp["sessions"] * 100, 1) if fp["sessions"] else 0,
                "avg_turns": round(sum(fp["avg_turns"]) / len(fp["avg_turns"]), 1) if fp["avg_turns"] else 0,
            }

        return PerformanceReport(
            total_sessions=total,
            avg_turns_per_session=round(avg_turns, 1),
            intent_distribution=dict(intent_dist.most_common()),
            completion_rate=round(completion_rate, 1),
            escalation_rate=round(escalation_rate, 1),
            top_conversion_events=dict(all_events.most_common(10)),
            flow_performance=flow_summary,
        )

    def analyze_ab_test(self, flow_name: str = "cancellation") -> Dict[str, ABTestResult]:
        """Analyze A/B test results for a specific flow."""
        from flow_engine import FlowState

        variants = defaultdict(list)
        for s in self.sessions:
            if s.flow_name == flow_name:
                variants[s.variant].append(s)

        results = {}
        for variant_name, sessions in variants.items():
            total = len(sessions)
            if total == 0:
                continue

            # Count conversion events
            event_counts = Counter()
            for s in sessions:
                for event in s.conversion_events:
                    event_counts[event] += 1

            # Avg turns
            turns = [s.turn_count for s in sessions]
            avg_turns = sum(turns) / len(turns)

            # Escalation rate
            escalated = sum(1 for s in sessions if s.state == FlowState.ESCALATED)

            # Completion rate
            completed = sum(1 for s in sessions if s.state == FlowState.COMPLETE)

            # Retention rate (for cancellation flow)
            retained = event_counts.get("retention_success", 0)
            retention_rate = retained / total * 100 if total else 0

            results[variant_name] = ABTestResult(
                variant=variant_name,
                total_sessions=total,
                conversion_events=dict(event_counts),
                avg_turns=round(avg_turns, 1),
                escalation_rate=round(escalated / total * 100, 1),
                completion_rate=round(completed / total * 100, 1),
                retention_rate=round(retention_rate, 1),
            )

        return results

    def generate_report(self, output_dir: str = "outputs") -> str:
        """Generate a Markdown performance report."""
        perf = self.compute_performance()
        ab_results = self.analyze_ab_test("cancellation")

        lines = []
        lines.append("# ConvoCommerce — Performance Report\n")
        lines.append(f"**Total Sessions:** {perf.total_sessions}\n")

        lines.append("## Overview Metrics\n")
        lines.append(f"| Metric | Value |")
        lines.append(f"|--------|-------|")
        lines.append(f"| Total Sessions | {perf.total_sessions} |")
        lines.append(f"| Avg Turns/Session | {perf.avg_turns_per_session} |")
        lines.append(f"| Completion Rate | {perf.completion_rate}% |")
        lines.append(f"| Escalation Rate | {perf.escalation_rate}% |")

        lines.append("\n## Intent Distribution\n")
        for intent, count in perf.intent_distribution.items():
            pct = count / perf.total_sessions * 100
            bar = "█" * int(pct / 2)
            lines.append(f"- `{intent}`: {count} ({pct:.0f}%) {bar}")

        lines.append("\n## Conversion Events\n")
        for event, count in perf.top_conversion_events.items():
            lines.append(f"- `{event}`: {count}")

        lines.append("\n## Flow Performance\n")
        lines.append("| Flow | Sessions | Completion | Avg Turns |")
        lines.append("|------|----------|------------|-----------|")
        for flow_name, metrics in perf.flow_performance.items():
            lines.append(f"| {flow_name} | {metrics['sessions']} | {metrics['completion_rate']}% | {metrics['avg_turns']} |")

        # A/B test results
        if ab_results:
            lines.append("\n## A/B Test Results — Cancellation Flow\n")
            lines.append("| Metric | " + " | ".join(ab_results.keys()) + " |")
            lines.append("|--------|" + "|".join(["--------"] * len(ab_results)) + "|")

            metrics_to_show = [
                ("Sessions", "total_sessions"),
                ("Completion Rate", "completion_rate"),
                ("Retention Rate", "retention_rate"),
                ("Escalation Rate", "escalation_rate"),
                ("Avg Turns", "avg_turns"),
            ]

            for label, attr in metrics_to_show:
                row = f"| {label} |"
                values = []
                for r in ab_results.values():
                    val = getattr(r, attr)
                    if isinstance(val, float):
                        val_str = f"{val}{'%' if 'rate' in attr.lower() else ''}"
                    else:
                        val_str = str(val)
                    values.append(val_str)
                    row += f" {val_str} |"
                lines.append(row)

            # Determine winner
            if len(ab_results) >= 2:
                variants = list(ab_results.values())
                if variants[0].retention_rate > variants[1].retention_rate:
                    winner = variants[0]
                    loser = variants[1]
                else:
                    winner = variants[1]
                    loser = variants[0]

                diff = winner.retention_rate - loser.retention_rate
                lines.append(f"\n**Winner: `{winner.variant}`** (+{diff:.1f}% retention)")

        report = "\n".join(lines)

        # Save
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        report_path = out / "performance_report.md"
        with open(report_path, "w") as f:
            f.write(report)

        # Save JSON
        data = {
            "performance": asdict(perf),
            "ab_test_results": {k: asdict(v) for k, v in ab_results.items()},
        }
        json_path = out / "ab_test_results.json"
        with open(json_path, "w") as f:
            json.dump(data, f, indent=2)

        print(f"Report saved to {report_path}")
        print(f"Data saved to {json_path}")
        return report
