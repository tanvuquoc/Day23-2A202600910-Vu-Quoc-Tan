"""Node functions for the LangGraph workflow.

Each function receives AgentState and returns a partial state update dict.
Do NOT mutate input state.
"""

from __future__ import annotations

import os
from typing import Literal

from pydantic import BaseModel, Field

from .llm import get_llm
from .state import AgentState, ApprovalDecision, Route, make_event


class ClassificationResult(BaseModel):
    route: Literal["simple", "tool", "missing_info", "risky", "error"] = Field(
        description="The selected support-ticket route."
    )
    reason: str = Field(description="Short reason for the selected route.")


def intake_node(state: AgentState) -> dict:
    """Normalize raw query."""

    query = state.get("query", "").strip()
    return {
        "query": query,
        "messages": [f"intake:{query[:80]}"],
        "events": [make_event("intake", "completed", "query normalized")],
    }


def classify_node(state: AgentState) -> dict:
    """Classify the query into a route using an LLM structured output."""

    query = state.get("query", "").strip()

    system_prompt = """
You are a support-ticket routing classifier.

Classify the user query into exactly one route:

- risky: actions with side effects, including refund, delete, send email,
  cancel subscription, update account, charge payment, or any irreversible action.
- tool: information lookup, such as order status, tracking, searching records.
- missing_info: vague or incomplete request without enough actionable detail.
- error: system failure, timeout, crash, service unavailable, cannot recover.
- simple: general support question answerable without tools or side effects.

Priority rule:
risky > tool > missing_info > error > simple.

Return only the structured output.
"""

    llm = get_llm(temperature=0.0)
    structured_llm = llm.with_structured_output(ClassificationResult)

    result = structured_llm.invoke(
        [
            ("system", system_prompt),
            ("human", f"Ticket query: {query}"),
        ]
    )

    route = result.route
    risk_level = "high" if route == Route.RISKY.value else "low"

    return {
        "route": route,
        "risk_level": risk_level,
        "messages": [f"classified:{route}"],
        "events": [
            make_event(
                "classify",
                "completed",
                f"classified as {route}",
                reason=result.reason,
            )
        ],
    }


def tool_node(state: AgentState) -> dict:
    """Execute a mock tool call.

    Error route simulates transient failures for retry testing.
    """

    route = state.get("route", "")
    query = state.get("query", "")
    attempt = int(state.get("attempt", 0))

    if route == Route.ERROR.value and attempt < 2:
        result = f"ERROR: transient tool failure on attempt {attempt} for query={query!r}"
    elif route == Route.RISKY.value:
        approval = state.get("approval") or {}
        if not approval.get("approved", False):
            result = "ERROR: risky action attempted without approval"
        else:
            proposed_action = state.get("proposed_action") or "risky support action"
            result = f"SUCCESS: approved action prepared safely: {proposed_action}"
    elif route == Route.TOOL.value:
        result = f"SUCCESS: mock lookup completed for query={query!r}. Status: processed."
    else:
        result = f"SUCCESS: mock tool completed for route={route} query={query!r}"

    return {
        "tool_results": [result],
        "events": [
            make_event(
                "tool",
                "completed" if not result.startswith("ERROR") else "error",
                result,
                attempt=attempt,
            )
        ],
    }


def evaluate_node(state: AgentState) -> dict:
    """Evaluate tool results — retry-loop gate."""

    tool_results = state.get("tool_results", []) or []
    latest_result = tool_results[-1] if tool_results else ""

    evaluation_result = "needs_retry" if "ERROR" in latest_result.upper() else "success"

    return {
        "evaluation_result": evaluation_result,
        "events": [
            make_event(
                "evaluate",
                "completed",
                f"evaluation_result={evaluation_result}",
                latest_result=latest_result,
            )
        ],
    }


def answer_node(state: AgentState) -> dict:
    """Generate a final response using an LLM grounded in context."""

    query = state.get("query", "")
    route = state.get("route", "")
    tool_results = state.get("tool_results", []) or []
    approval = state.get("approval")
    pending_question = state.get("pending_question")
    proposed_action = state.get("proposed_action")

    context = {
        "route": route,
        "tool_results": tool_results,
        "approval": approval,
        "pending_question": pending_question,
        "proposed_action": proposed_action,
    }

    prompt = f"""
You are a concise support agent.

Original user query:
{query}

Workflow context:
{context}

Write a helpful final response.
Rules:
- Be grounded only in the provided workflow context.
- Do not claim that a real refund, deletion, email, or database update has been executed.
- For approved risky actions, say the action has been prepared/approved for processing, not completed in a real external system.
- For tool lookup, summarize the mock result.
- Keep the answer short and professional.
"""

    llm = get_llm(temperature=0.2)
    response = llm.invoke(prompt)

    final_answer = getattr(response, "content", str(response))

    return {
        "final_answer": final_answer,
        "messages": [f"answer:{final_answer[:80]}"],
        "events": [make_event("answer", "completed", "final answer generated")],
    }


def ask_clarification_node(state: AgentState) -> dict:
    """Ask for missing information instead of hallucinating."""

    query = state.get("query", "")

    pending_question = (
        "Could you provide more details about what needs to be fixed, "
        "including the affected order/account, the issue observed, and the expected outcome?"
    )

    final_answer = (
        f"I need more information to help with your request: {query!r}. "
        f"{pending_question}"
    )

    return {
        "pending_question": pending_question,
        "final_answer": final_answer,
        "messages": ["clarification_requested"],
        "events": [make_event("clarify", "completed", "clarification requested")],
    }


def risky_action_node(state: AgentState) -> dict:
    """Prepare a risky action for human approval."""

    query = state.get("query", "")

    proposed_action = (
        "Review and approve the requested high-risk support action before execution. "
        f"Original request: {query}"
    )

    return {
        "proposed_action": proposed_action,
        "risk_level": "high",
        "messages": ["risky_action_prepared"],
        "events": [
            make_event(
                "risky_action",
                "completed",
                "risky action prepared for approval",
                proposed_action=proposed_action,
            )
        ],
    }


def approval_node(state: AgentState) -> dict:
    """Human-in-the-loop approval step.

    Default: mock approval so tests and scenario runs finish automatically.
    Extension: set LANGGRAPH_INTERRUPT=true for real interrupt flow.
    """

    interrupt_enabled = os.getenv("LANGGRAPH_INTERRUPT", "false").lower() == "true"

    if interrupt_enabled:
        from langgraph.types import interrupt

        decision = interrupt(
            {
                "action": state.get("proposed_action"),
                "risk": state.get("risk_level"),
                "evidence": state.get("tool_results", []),
            }
        )

        if isinstance(decision, dict):
            approval = {
                "approved": bool(decision.get("approved", False)),
                "reviewer": str(decision.get("reviewer", "human-reviewer")),
                "comment": str(decision.get("comment", "")),
            }
        else:
            approval = ApprovalDecision(
                approved=False,
                reviewer="human-reviewer",
                comment="Invalid approval payload",
            ).model_dump()
    else:
        approval = ApprovalDecision(
            approved=True,
            reviewer="mock-reviewer",
            comment="Mock approval for lab scenario execution.",
        ).model_dump()

    return {
        "approval": approval,
        "messages": [f"approval:{approval['approved']}"],
        "events": [
            make_event(
                "approval",
                "completed",
                "approval decision recorded",
                approval=approval,
            )
        ],
    }


def retry_or_fallback_node(state: AgentState) -> dict:
    """Record a retry attempt."""

    current_attempt = int(state.get("attempt", 0))
    next_attempt = current_attempt + 1
    max_attempts = int(state.get("max_attempts", 3))

    error_message = f"Retry attempt {next_attempt}/{max_attempts}"

    return {
        "attempt": next_attempt,
        "errors": [error_message],
        "messages": [f"retry:{next_attempt}"],
        "events": [
            make_event(
                "retry",
                "completed",
                error_message,
                attempt=next_attempt,
                max_attempts=max_attempts,
            )
        ],
    }


def dead_letter_node(state: AgentState) -> dict:
    """Handle unresolvable failures after max retries exceeded."""

    attempt = int(state.get("attempt", 0))
    max_attempts = int(state.get("max_attempts", 3))

    final_answer = (
        "The request could not be completed automatically after retry attempts. "
        "It has been escalated for manual review."
    )

    return {
        "final_answer": final_answer,
        "errors": [f"Dead letter after {attempt}/{max_attempts} attempts"],
        "messages": ["dead_letter"],
        "events": [
            make_event(
                "dead_letter",
                "completed",
                "moved to manual review",
                attempt=attempt,
                max_attempts=max_attempts,
            )
        ],
    }


def finalize_node(state: AgentState) -> dict:
    """Emit a final audit event."""

    return {
        "events": [make_event("finalize", "completed", "workflow finished")],
    }