"""Specialist agent for standardized local RNA prediction runs."""

from app.schemas import ExperimentCreateRequest, ExperimentResponse
from experiments.service import ExperimentService


class ExperimentAgent:
    name = "experiment_agent"

    def __init__(self, service: ExperimentService):
        self.service = service

    async def run(
        self,
        *,
        name: str,
        model_name: str,
        sequence: str,
        parameters: dict,
        max_retries: int | None,
    ) -> ExperimentResponse:
        return await self.service.create_and_run(
            ExperimentCreateRequest(
                name=name,
                model_name=model_name,
                sequence=sequence,
                parameters=parameters,
                max_retries=max_retries,
            )
        )
