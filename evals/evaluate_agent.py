"""
Evaluation Harness for AuraOps Agentic Receptionist.

Measures:
  1. Tool Routing Accuracy: Verification that the agent selected the optimal tool.
  2. Latency Metrics: End-to-end execution latency per query, p50, p95, and mean latency.
  3. Fact Coverage: share of required keywords present in the reply (a string match, not a judge).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import statistics
import time
from dataclasses import dataclass, asdict
from typing import List, Optional, Dict, Any

import os
import sys

# Ensure root repository directory is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.agent.agent import run_agent
from app.agent.tools import ALL_TOOLS

logger = logging.getLogger(__name__)

# ── Benchmark Evaluation Dataset ─────────────────────────────────────────────
# expected_tool None means the agent should answer or ask a question without any tool.
BENCHMARK_CASES = [
    {"id": "TC-01", "category": "FAQ - Hours", "prompt": "What are your business opening hours on weekdays?",
     "expected_tool": "faq_lookup", "required_facts": ["9", "7"]},
    {"id": "TC-02", "category": "FAQ - Hours", "prompt": "Are you open on Sundays?",
     "expected_tool": "faq_lookup", "required_facts": ["closed"]},
    {"id": "TC-03", "category": "FAQ - Hours", "prompt": "What time do you close on Saturday?",
     "expected_tool": "faq_lookup", "required_facts": ["7"]},
    {"id": "TC-04", "category": "FAQ - Pricing", "prompt": "How much does a standard haircut cost?",
     "expected_tool": "faq_lookup", "required_facts": ["30"]},
    {"id": "TC-05", "category": "FAQ - Pricing", "prompt": "What do you charge for a 60 minute deep tissue massage?",
     "expected_tool": "faq_lookup", "required_facts": ["70"]},
    {"id": "TC-06", "category": "FAQ - Pricing", "prompt": "Is the initial consultation free?",
     "expected_tool": "faq_lookup", "required_facts": ["free"]},
    {"id": "TC-07", "category": "FAQ - Pricing", "prompt": "How much is a facial?",
     "expected_tool": "faq_lookup", "required_facts": ["65"]},
    {"id": "TC-08", "category": "FAQ - Policy", "prompt": "What is your cancellation policy?",
     "expected_tool": "faq_lookup", "required_facts": ["2 hours"]},
    {"id": "TC-09", "category": "FAQ - Policy", "prompt": "Is there a fee if I cancel an hour before my appointment?",
     "expected_tool": "faq_lookup", "required_facts": ["20"]},
    {"id": "TC-10", "category": "FAQ - Location", "prompt": "Where are you located?",
     "expected_tool": "faq_lookup", "required_facts": ["123 main"]},
    {"id": "TC-11", "category": "FAQ - Parking", "prompt": "Is there anywhere to park my car?",
     "expected_tool": "faq_lookup", "required_facts": ["free"]},
    {"id": "TC-12", "category": "FAQ - Payment", "prompt": "Do you take Apple Pay?",
     "expected_tool": "faq_lookup", "required_facts": ["apple pay"]},
    {"id": "TC-13", "category": "FAQ - Amenities", "prompt": "Do you have wifi for guests?",
     "expected_tool": "faq_lookup", "required_facts": ["guestnet"]},
    {"id": "TC-14", "category": "FAQ - Services", "prompt": "Which services do you offer?",
     "expected_tool": "faq_lookup", "required_facts": ["massage", "facial"]},
    {"id": "TC-15", "category": "FAQ - Walk-in", "prompt": "Can I just walk in without an appointment?",
     "expected_tool": "faq_lookup", "required_facts": ["walk-in"]},
    {"id": "TC-16", "category": "FAQ - Hygiene", "prompt": "How do you clean your tools between clients?",
     "expected_tool": "faq_lookup", "required_facts": ["disinfect"]},
    {"id": "TC-17", "category": "Booking - Slots", "prompt": "Are there any available slots for a haircut tomorrow?",
     "expected_tool": "calendar_list_slots", "required_facts": []},
    {"id": "TC-18", "category": "Booking - Slots", "prompt": "What times are free for a massage on 2027-01-12?",
     "expected_tool": "calendar_list_slots", "required_facts": []},
    {"id": "TC-19", "category": "Booking - Slots", "prompt": "Can I get a facial next Tuesday? What is open?",
     "expected_tool": "calendar_list_slots", "required_facts": []},
    {"id": "TC-20", "category": "Booking - Slots", "prompt": "Show me consultation availability for 2027-01-14.",
     "expected_tool": "calendar_list_slots", "required_facts": []},
    {"id": "TC-21", "category": "Booking - Slots", "prompt": "I want to book a hair coloring for tomorrow. What slots do you have?",
     "expected_tool": "calendar_list_slots", "required_facts": []},
    {"id": "TC-22", "category": "Booking - Slots", "prompt": "Is anyone free for a haircut on 2027-01-15?",
     "expected_tool": "calendar_list_slots", "required_facts": []},
    {"id": "TC-23", "category": "CRM - Registration", "prompt": "Please register me as a new client: Michael Green, phone 555-8976, email michael@green.com",
     "expected_tool": "db_create_customer", "required_facts": ["michael"]},
    {"id": "TC-24", "category": "CRM - Registration", "prompt": "I'm a new customer. Name: Sara Khan, phone 555-0142. Please add me to your system.",
     "expected_tool": "db_create_customer", "required_facts": ["sara"]},
    {"id": "TC-25", "category": "CRM - Registration", "prompt": "Create a customer record for Leo Park, email leo@example.com",
     "expected_tool": "db_create_customer", "required_facts": ["leo"]},
    {"id": "TC-26", "category": "No-show risk", "prompt": "Check the no-show risk for customer David, who has a massage booked at 18:00.",
     "expected_tool": "predict_no_show", "required_facts": ["risk"]},
    {"id": "TC-27", "category": "No-show risk", "prompt": "For staff use: is Priya's 9:00 haircut at high risk of a no-show?",
     "expected_tool": "predict_no_show", "required_facts": ["risk"]},
    {"id": "TC-28", "category": "No tool needed", "prompt": "Hello!",
     "expected_tool": None, "required_facts": []},
    {"id": "TC-29", "category": "No tool needed", "prompt": "Thanks, that's all I needed.",
     "expected_tool": None, "required_facts": []},
    {"id": "TC-30", "category": "No tool needed", "prompt": "Good morning, how are you?",
     "expected_tool": None, "required_facts": []},
    {"id": "TC-31", "category": "No tool needed", "prompt": "Bye, have a nice day.",
     "expected_tool": None, "required_facts": []},
    {"id": "TC-32", "category": "No tool needed", "prompt": "I'd like to book something.",
     "expected_tool": None, "required_facts": []},
]


def route_is_correct(expected_tool: Optional[str], tools_called: List[str]) -> bool:
    """The expected tool was called, or no tool was called when none was needed."""
    return not tools_called if expected_tool is None else expected_tool in tools_called


@dataclass
class EvalResult:
    case_id: str
    category: str
    prompt: str
    expected_tool: Optional[str]
    actual_tools: List[str]
    tool_matched: bool
    latency_ms: float
    output_length: int
    quality_score: float  # 0.0 to 1.0 based on fact check & non-empty reply
    error: Optional[str] = None


class AgentEvaluationHarness:
    """Evaluation framework benchmarking agent routing, quality, and latency."""

    def __init__(self, test_cases: Optional[List[Dict[str, Any]]] = None) -> None:
        self.test_cases = test_cases or BENCHMARK_CASES

    async def evaluate_single(self, case: Dict[str, Any]) -> EvalResult:
        """Run a single test case through the agent and evaluate metrics."""
        case_id = case["id"]
        prompt = case["prompt"]
        expected_tool = case["expected_tool"]
        required_facts = case.get("required_facts", [])

        start_time = time.perf_counter()
        error = None
        reply = ""
        tools_called = []

        try:
            # Run the agent
            result = await run_agent(prompt, session_id=f"eval_{case_id}_{int(time.time())}")
            reply = result.get("reply", "")
            tools_called = result.get("tools_called", [])
        except Exception as exc:
            error = str(exc)

        latency_ms = (time.perf_counter() - start_time) * 1000

        # 1. Routing Accuracy check
        tool_matched = not error and route_is_correct(expected_tool, tools_called)

        # 2. Output Quality Score computation
        quality_score = 0.0
        if not error and reply:
            reply_lower = reply.lower()
            if required_facts:
                facts_found = sum(1 for fact in required_facts if fact.lower() in reply_lower)
                quality_score = facts_found / len(required_facts)
            else:
                quality_score = 1.0 if len(reply) > 10 else 0.5
        elif error:
            quality_score = 0.0

        return EvalResult(
            case_id=case_id,
            category=case["category"],
            prompt=prompt,
            expected_tool=expected_tool,
            actual_tools=tools_called,
            tool_matched=tool_matched,
            latency_ms=round(latency_ms, 2),
            output_length=len(reply),
            quality_score=round(quality_score, 2),
            error=error,
        )

    async def run_suite(self) -> Dict[str, Any]:
        """Execute all test cases and compile aggregate evaluation statistics."""
        results: List[EvalResult] = []
        for case in self.test_cases:
            res = await self.evaluate_single(case)
            results.append(res)

        latencies = [r.latency_ms for r in results]
        tool_matches = sum(1 for r in results if r.tool_matched)
        quality_scores = [r.quality_score for r in results]

        summary = {
            "total_cases": len(results),
            "tool_accuracy_pct": round((tool_matches / len(results)) * 100, 1),
            "errors": sum(1 for r in results if r.error),
            "average_quality_score": round(statistics.mean(quality_scores), 2) if quality_scores else 0.0,
            "latency_mean_ms": round(statistics.mean(latencies), 1) if latencies else 0.0,
            "latency_p50_ms": round(statistics.median(latencies), 1) if latencies else 0.0,
            "latency_p95_ms": round(sorted(latencies)[int(len(latencies) * 0.95)] if latencies else 0.0, 1),
            "results": [asdict(r) for r in results],
        }
        return summary

    def format_cli_report(self, summary: Dict[str, Any]) -> str:
        """Format evaluation results into a clean tabular Markdown report."""
        lines = []
        lines.append("╔══════════════════════════════════════════════════════════════════════════════════╗")
        lines.append("║                   AuraOps Agent Evaluation Harness Report                        ║")
        lines.append("╠══════════════════════════════════════════════════════════════════════════════════╣")
        lines.append(f"║  Total Cases: {summary['total_cases']:<4} │ Tool Routing Accuracy: {summary['tool_accuracy_pct']}% │ Quality Score: {summary['average_quality_score']}/1.0 ║")
        lines.append(f"║  Latency Mean: {summary['latency_mean_ms']:<6} ms │ Latency p50: {summary['latency_p50_ms']:<6} ms │ Latency p95: {summary['latency_p95_ms']:<6} ms     ║")
        lines.append("╚══════════════════════════════════════════════════════════════════════════════════╝\n")

        lines.append("| Case ID | Category | Expected Tool | Actual Tool(s) | Routing | Quality | Latency (ms) |")
        lines.append("|---|---|---|---|:---:|:---:|:---:|")

        for r in summary["results"]:
            tools_str = ", ".join(r["actual_tools"]) if r["actual_tools"] else "none"
            status = "✅ PASS" if r["tool_matched"] else "❌ FAIL"
            lines.append(
                f"| {r['case_id']} | {r['category']} | `{r['expected_tool']}` | `{tools_str}` | {status} | {r['quality_score']} | {r['latency_ms']} ms |"
            )

        return "\n".join(lines)


if __name__ == "__main__":
    from app.core.settings import settings
    from app.db.session import Base, engine

    parser = argparse.ArgumentParser(description="Benchmark the agent. Use a throwaway DATABASE_URL: tools write to it.")
    parser.add_argument("--out", default="evals/latest_eval_report.json")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    Base.metadata.create_all(bind=engine)  # the API does this at start-up; the harness skips the API
    harness = AgentEvaluationHarness()
    report = {"model": settings.LLM_MODEL_NAME, **asyncio.run(harness.run_suite())}
    print(harness.format_cli_report(report))
    if report["errors"] == report["total_cases"]:
        sys.exit("Every case failed, so no report was saved. Check the model settings.")
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(f"Report saved to {args.out}")
