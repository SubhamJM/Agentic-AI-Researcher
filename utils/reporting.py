import re
from html import escape
from urllib.parse import quote

from graph.state import ResearchState


def plain_markdown(text: str) -> str:
    return re.sub(r"([\\`*_{}\[\]()#+.!|~-])", r"\\\1", escape(text, quote=False))


def citation_numbers(response: ResearchState) -> dict[str, int]:
    numbers = {}
    report = response["report"]
    for claim in report.executive_summary + report.findings:
        for evidence_id in claim.evidence_ids:
            numbers.setdefault(evidence_id, len(numbers) + 1)
    return numbers


def citation_link(response: ResearchState, evidence_id: str, number: int) -> str:
    evidence = response["evidence"][evidence_id]
    source = response["sources"][evidence.source_url]
    url = quote(source.url, safe=":/?&=%#[]@!$'()*+,;~")
    return f"[Source {number}](<{url}>)"


def format_report(response: ResearchState) -> str:
    report = response["report"]
    numbers = citation_numbers(response)
    status = "Research coverage accepted" if response["is_complete"] else "Research limit reached; unresolved questions remain"
    lines = [f"# {plain_markdown(response['topic'])}", "", status, "", f"Research iterations: {response['iteration']}"]

    for heading, claims in [("Executive Summary", report.executive_summary), ("Findings", report.findings)]:
        lines.extend(["", f"## {heading}", ""])
        if not claims:
            lines.append("No claims passed evidence review in this section.")
        for claim in claims:
            links = " ".join(citation_link(response, item_id, numbers[item_id]) for item_id in claim.evidence_ids)
            lines.append(f"- {plain_markdown(claim.text)} {links}")

    if report.open_questions:
        lines.extend(["", "## Open Questions", ""])
        lines.extend(f"- {plain_markdown(question)}" for question in report.open_questions)

    if numbers:
        lines.extend(["", "## Cited Evidence"])
        for item_id, number in numbers.items():
            item = response["evidence"][item_id]
            source = response["sources"][item.source_url]
            lines.extend([
                "", f"### {number}. {plain_markdown(source.title)}",
                citation_link(response, item_id, number), "",
                f"Retrieval method: {item.retrieval_method.replace('_', ' ')}", ""
            ])
            lines.extend(f"> {plain_markdown(line)}" for line in item.text.splitlines())

    return "\n".join(lines) + "\n"
