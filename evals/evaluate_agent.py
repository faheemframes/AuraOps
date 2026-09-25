"""
Evaluation Harness for AuraOps Agentic Receptionist.

Measures:
  1. Tool Routing Accuracy: Verification that the agent selected the optimal tool.
  2. Latency Metrics: End-to-end execution latency per query, p50, p95, and mean latency.
  3. Output Quality & Factuality: Semantic keyword/fact coverage and absence of refusal errors.
"""

from __future__ import annotations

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
BENCHMARK_CASES = [
    {
        "id": "TC-01",
        "category": "FAQ - Hours",
        "prompt": "What are your business opening hours on weekdays?",
        "expected_tool": "faq_lookup",
        "required_facts": ["9", "monday"],
    },
    {
        "id": "TC-02",
        "category": "FAQ - Pricing",
        "prompt": "How much does a standard haircut and deep tissue massage cost?",
        "expected_tool": "faq_lookup",
        "required_facts": ["30", "70"],
    },
    {
        "id": "TC-03",
        "category": "FAQ - Cancellation",
        "prompt": "What is your appointment cancellation and refund policy?",
        "expected_tool": "faq_lookup",
        "required_facts": ["2 hours", "cancel"],
    },
    {
        "id": "TC-04",
        "category": "Booking - Slot Discovery",
        "prompt": "Are there any available slots for a haircut tomorrow?",
        "expected_tool": "calendar_list_slots",
        "required_facts": [],
    },
    {
        "id": "TC-05",
        "category": "CRM - Customer Registration",
        "prompt": "Please register me as a new client: Michael Green, phone 555-8976, email michael@green.com",
        "expected_tool": "db_create_customer",
        "required_facts": ["michael"],
    },
    {
        "id": "TC-06",
        "category": "Analytics - No-Show Risk",
        "prompt": "Evaluate no-show risk probability for customer David booking a late massage slot at 18:00",
        "expected_tool": "predict_no_show",
        "required_facts": ["risk"],
    },
]


@dataclass
class EvalResult:
    case_id: str
    category: str
    prompt: str
    expected_tool: str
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
        tool_matched = expected_tool in tools_called if expected_tool else True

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
    logging.basicConfig(level=logging.INFO)
    print("\nStarting AuraOps Evaluation Harness Benchmark...")
    harness = AgentEvaluationHarness()
    report = asyncio.run(harness.run_suite())
    print(harness.format_cli_report(report))
    with open("evals/latest_eval_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print("Report saved to evals/latest_eval_report.json\n")
