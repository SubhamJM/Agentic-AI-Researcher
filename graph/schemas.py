from pydantic import BaseModel, Field


class QueryOutput(BaseModel):
    queries: list[str] = Field(
        description="Search queries for the research topic"
    )


class SummaryOutput(BaseModel):
    summary: str = Field(
        description="Summary of research findings"
    )


class CompletionOutput(BaseModel):
    is_complete: bool = Field(
        description="Whether research is complete"
    )

    missing_aspects: list[str] = Field(
        description="Aspects requiring further research"
    )
