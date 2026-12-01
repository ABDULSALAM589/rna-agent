"""Reporting specialist for persisted agentic benchmark runs."""

from __future__ import annotations


class ReportingAgent:
    name = "reporting_agent"

    @staticmethod
    def summary(run) -> str:
        accepted = len(run.target_ids)
        excluded = len(run.excluded_targets)
        return (
            f"Run #{run.id} completed with {accepted} accepted target(s), "
            f"{excluded} excluded target(s), {run.completed_jobs} successful job(s), "
            f"and {run.failed_jobs} failed job(s)."
        )
