"""Report generation helper for the Day 08 LangGraph lab."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .metrics import MetricsReport


def _get(obj: Any, key: str, default: Any = None) -> Any:
    """Read value from either a Pydantic object or a dict."""

    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _fmt_bool(value: Any) -> str:
    """Format boolean-like values for markdown tables."""

    return "yes" if bool(value) else "no"


def render_report(metrics: MetricsReport) -> str:
    """Render a complete markdown report from metrics data."""

    scenario_rows: list[str] = []

    for item in metrics.scenario_metrics:
        scenario_rows.append(
            "| "
            f"{_get(item, 'scenario_id', '')} | "
            f"{_get(item, 'expected_route', '')} | "
            f"{_get(item, 'actual_route', '')} | "
            f"{_fmt_bool(_get(item, 'success', False))} | "
            f"{_get(item, 'nodes_visited', 0)} | "
            f"{_get(item, 'retry_count', 0)} | "
            f"{_get(item, 'interrupt_count', 0)} | "
            f"{_fmt_bool(_get(item, 'approval_required', False))} | "
            f"{_fmt_bool(_get(item, 'approval_observed', False))} |"
        )

    scenario_table = "\n".join(scenario_rows)

    return f"""# Day 08 Lab Report: LangGraph Agentic Orchestration

## 1. Student information

- Name: Vu Quoc Tan
- Lab: Phase 2 Track 3 Day 08 - LangGraph Agent
- Topic: Stateful support-ticket workflow with routing, retry, HITL, persistence, and metrics

## 2. Objective

The objective of this lab is to build a production-oriented LangGraph workflow for support-ticket handling. The workflow must classify incoming requests, route them to the correct path, handle tool calls, ask for clarification when needed, apply human approval for risky actions, retry transient failures, and export metrics for evaluation.

The implementation focuses on four production requirements:

1. Explicit state management
2. Conditional routing
3. Bounded retry and safe fallback
4. Observability through trace events and metrics

## 3. Architecture overview

The graph follows this high-level workflow:

```text
START
  -> intake
  -> classify
  -> conditional routing
       simple        -> answer -> finalize -> END
       tool          -> tool -> evaluate -> answer/retry -> finalize -> END
       missing_info  -> clarify -> finalize -> END
       risky         -> risky_action -> approval -> tool/clarify -> evaluate -> answer -> finalize -> END
       error         -> retry -> tool/dead_letter -> evaluate -> answer/finalize -> END
```

### Main nodes

| Node | Role |
|---|---|
| intake | Normalize the input query and initialize trace messages |
| classify | Use an LLM with structured output to classify the ticket route |
| tool | Simulate support-system lookup or action preparation |
| evaluate | Check whether the tool result is successful or needs retry |
| retry | Increment the retry counter and route back safely |
| risky_action | Prepare high-risk actions for approval |
| approval | Mock human-in-the-loop approval step |
| clarify | Ask the user for missing information |
| answer | Use the LLM to generate the final grounded response |
| dead_letter | Escalate unresolved failures to manual review |
| finalize | Add a final audit event before ending the workflow |

## 4. State schema design

The state is designed to be typed, lean, and serializable. Fields that represent the latest status use overwrite semantics. Fields that represent history use append semantics through reducers.

| Field | Update behavior | Purpose |
|---|---|---|
| thread_id | overwrite | Identifies one workflow run |
| scenario_id | overwrite | Links the run to one test scenario |
| query | overwrite | Stores the normalized user query |
| route | overwrite | Stores the selected route |
| risk_level | overwrite | Stores current risk level |
| attempt | overwrite | Tracks current retry attempt |
| max_attempts | overwrite | Prevents infinite retry loops |
| evaluation_result | overwrite | Decides whether to answer or retry |
| pending_question | overwrite | Stores clarification question |
| proposed_action | overwrite | Stores risky action proposal |
| approval | overwrite | Stores latest human approval decision |
| final_answer | overwrite | Stores final response |
| messages | append | Keeps message-level trace |
| tool_results | append | Keeps all tool outputs |
| errors | append | Keeps retry and error history |
| events | append | Keeps audit events for metrics |

## 5. Routing logic

The routing policy is based on the current state after classification and evaluation.

| Condition | Next step |
|---|---|
| route = simple | answer |
| route = tool | tool |
| route = missing_info | clarify |
| route = risky | risky_action -> approval |
| route = error | retry |
| tool result is successful | answer |
| tool result has error and attempt < max_attempts | retry |
| retry limit exceeded | dead_letter |
| approval is granted | tool |
| approval is rejected | clarify |

This avoids a single linear chain and allows the workflow to handle loops, branches, approval, and failure recovery.

## 6. Human-in-the-loop design

Risky requests such as refunds, account deletion, cancellation, email sending, or other irreversible actions are not executed directly. They are routed to the `risky_action` node first, where a proposed action is prepared. Then the `approval` node records a reviewer decision.

In this lab version, approval is mocked so the scenarios can run automatically. The design still preserves the key HITL structure:

1. Detect risky action
2. Prepare evidence and proposed action
3. Record approval decision
4. Continue only if approved
5. Avoid destructive execution without approval

## 7. Error recovery design

The error recovery logic has three layers:

1. Retry transient failures
2. Stop retrying after `max_attempts`
3. Escalate unresolved failures to `dead_letter`

The retry node increments the attempt count and records the retry event. This prevents infinite loops and makes failure behavior measurable.

## 8. Metrics summary

| Metric | Value |
|---|---:|
| Total scenarios | {metrics.total_scenarios} |
| Success rate | {metrics.success_rate:.2%} |
| Average nodes visited | {metrics.avg_nodes_visited:.2f} |
| Total retries | {metrics.total_retries} |
| Total interrupts | {metrics.total_interrupts} |
| Resume success | {_fmt_bool(metrics.resume_success)} |

## 9. Scenario results

| Scenario | Expected route | Actual route | Success | Nodes visited | Retries | Interrupts | Approval required | Approval observed |
|---|---|---|---|---:|---:|---:|---|---|
{scenario_table}

## 10. Failure analysis

### 10.1 Missing information

When the request is vague or lacks important details, the graph routes to `clarify`. This prevents the agent from hallucinating missing information. The final response asks the user for the required details instead of making unsupported assumptions.

### 10.2 Risky action

Risky actions are routed to `risky_action` and `approval` before any tool action. This is important because actions such as refunds, account deletion, or sending emails can have real business impact. The graph records the approval state before continuing.

### 10.3 Transient tool failure

For simulated tool failures, the graph routes through `evaluate` and then `retry`. The retry path is bounded by `max_attempts`, so the workflow cannot loop forever.

### 10.4 Max retry failure

If the retry limit is exceeded, the request is moved to `dead_letter`. This is safer than repeatedly calling a failing tool and gives a clear path for manual review.

## 11. Persistence and recovery evidence

The graph is compiled with a checkpointer. Each scenario uses a unique `thread_id`, which allows the workflow state to be separated by run.

The current implementation supports:

- Memory checkpointer for simple local execution
- SQLite checkpointer for persistent local checkpointing

This makes it possible to inspect state history and extend the lab toward crash-resume or time-travel debugging.

## 12. Production considerations

To make this workflow closer to production, the following areas should be improved:

1. Replace mock tools with real support-system APIs.
2. Replace mock approval with a real reviewer interface.
3. Add idempotency keys for destructive actions.
4. Store checkpoints in SQLite or Postgres instead of memory.
5. Add per-node latency metrics.
6. Add stronger validation for tool outputs and approval payloads.
7. Add dashboard-style observability for traces, retries, and failures.

## 13. Conclusion

This lab demonstrates why a graph-based workflow is more suitable than a linear chain for production agents. LangGraph allows the agent to maintain state, route dynamically, retry safely, pause for human approval, record trace events, and export metrics for evaluation.

The final implementation is not only a runnable demo, but also a small production-style workflow with state management, auditability, and recovery behavior.
"""


def write_report(metrics: MetricsReport, output_path: str | Path) -> None:
    """Write the rendered markdown report to a file."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_report(metrics), encoding="utf-8")