from typing import Literal
from pydantic import BaseModel, Field


class QueryOutput(BaseModel):
    queries: list[str] = Field(
        description="Search queries for the research topic"
    )


class Source(BaseModel):
    url: str
    title: str


class Evidence(BaseModel):
    id: str
    source_url: str
    text: str
    query: str
    retrieval_method: str


class Claim(BaseModel):
    text: str
    evidence_ids: list[str] = Field(min_length=1)


class ReportOutput(BaseModel):
    executive_summary: list[Claim]
    findings: list[Claim]
    open_questions: list[str]

    def summary_text(self) -> str:
        summary = "\n".join(claim.text for claim in self.executive_summary + self.findings)
        if self.open_questions:
            summary += "\nOpen questions:\n" + "\n".join(self.open_questions)
        return summary.strip()


class ClaimReview(BaseModel):
    claim_id: str
    status: Literal["supported", "insufficient", "contradicted"]
    reason: str
    search_query: str = Field(description="Targeted follow-up query, or an empty string if unnecessary")


class CompletionOutput(BaseModel):
    reviews: list[ClaimReview]
    is_complete: bool = Field(
        description="Whether the supported findings adequately cover the research topic"
    )

    missing_aspects: list[str] = Field(
        description="Aspects requiring further research"
    )
