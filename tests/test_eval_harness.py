"""
Integration and regression tests for the Agent Evaluation Harness.
Ensures tool routing, latency tracking, and quality score calculations
execute reliably and pass quality assertions.
"""

from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, patch

from evals.evaluate_agent import AgentEvaluationHarness, BENCHMARK_CASES


@pytest.mark.asyncio
async def test_evaluation_harness_structure():
    """Verify that benchmark dataset has required fields."""
    assert len(BENCHMARK_CASES) >= 5
    for case in BENCHMARK_CASES:
        assert "id" in case
        assert "prompt" in case
        assert "expected_tool" in case
        assert "category" in case


@pytest.mark.asyncio
async def test_evaluation_harness_single_case_success():
    """Test single test case evaluation with mock agent execution."""
    harness = AgentEvaluationHarness()

    sample_case = {
        "id": "TC-TEST",
        "category": "FAQ - Test",
        "prompt": "What are your opening hours?",
        "expected_tool": "faq_lookup",
        "required_facts": ["9", "monday"],
    }

    mock_agent_response = {
        "reply": "We are open Monday to Saturday starting at 9 AM.",
        "tools_called": ["faq_lookup"],
        "usage": None,
    }

    with patch("evals.evaluate_agent.run_agent", new_callable=AsyncMock) as mock_run:
        mock_run.return_value = mock_agent_response
        result = await harness.evaluate_single(sample_case)

        assert result.case_id == "TC-TEST"
        assert result.tool_matched is True
        assert result.quality_score == 1.0
        assert result.latency_ms > 0
        assert result.error is None


@pytest.mark.asyncio
async def test_evaluation_harness_suite_aggregation():
    """Test full suite evaluation, aggregate calculations, and report generation."""
    harness = AgentEvaluationHarness([
        {"id": "A", "category": "FAQ", "prompt": "What are your hours?", "expected_tool": "faq_lookup",
         "required_facts": ["9", "monday"]},
        {"id": "B", "category": "FAQ", "prompt": "How much does a haircut cost?", "expected_tool": "faq_lookup",
         "required_facts": ["30"]},
        {"id": "C", "category": "FAQ", "prompt": "Can I cancel?", "expected_tool": "faq_lookup",
         "required_facts": ["2 hours"]},
    ])

    def mock_agent_side_effect(prompt, session_id=None):
        if "hours" in prompt.lower():
            return {"reply": "We are open Monday at 9 AM.", "tools_called": ["faq_lookup"]}
        elif "cost" in prompt.lower() or "price" in prompt.lower():
            return {"reply": "Haircuts are $30 and massage is $70.", "tools_called": ["faq_lookup"]}
        else:
            return {"reply": "You can cancel up to 2 hours in advance.", "tools_called": ["faq_lookup"]}

    with patch("evals.evaluate_agent.run_agent", new_callable=AsyncMock) as mock_run:
        mock_run.side_effect = mock_agent_side_effect
        summary = await harness.run_suite()

        assert summary["total_cases"] == 3
        assert summary["tool_accuracy_pct"] == 100.0
        assert summary["average_quality_score"] > 0.8
        assert summary["latency_mean_ms"] >= 0.0
        assert "latency_p50_ms" in summary
        assert "latency_p95_ms" in summary

        # Ensure Markdown CLI report formats correctly
        cli_report = harness.format_cli_report(summary)
        assert "AuraOps Agent Evaluation Harness Report" in cli_report
        assert "Tool Routing Accuracy: 100.0%" in cli_report
