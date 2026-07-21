"""
Multi-Agent AI Research Assistant
Implements a manager agent that orchestrates specialist agents (Judge & Analyst)
to produce grounded, source-based research reports using OpenAI Agents SDK and Olostep Web API.
"""

import asyncio
import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import validators
from dotenv import load_dotenv
from olostep import Olostep
from pydantic import BaseModel, Field

from agents import (
    Agent,
    Runner,
    custom_span,
    flush_traces,
    function_tool,
    gen_trace_id,
    trace,
)

# Load environment variables
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OLOSTEP_API_KEY = os.getenv("OLOSTEP_API_KEY")

# Model configuration
MODEL = "gpt-5.4-mini"

# ============================================================================
# SECTION 1: STRUCTURED OUTPUT MODELS
# ============================================================================

class Judgment(BaseModel):
    """Quality judgment for research evidence."""

    is_good_enough: bool = Field(
        description="Whether the answer is sufficient for the user query, meaning score >= 0.85."
    )
    score: float = Field(ge=0, le=1, description="Quality score from 0 to 1.")
    reason: str = Field(description="Short explanation of the decision.")
    missing_information: list[str] = Field(
        default_factory=list, description="Important gaps to fix."
    )


class MarkdownResearchReport(BaseModel):
    """Final structured research report in Markdown format."""

    markdown_report: str = Field(
        description="Complete Markdown report with polished headings, clear analysis, "
        "reader-friendly structure, and citations."
    )

# ============================================================================
# SECTION 2: HELPER FUNCTIONS
# ============================================================================


class OlostepError(RuntimeError):
    """Raised when an Olostep SDK request fails."""


def require_olostep_key() -> str:
    """Validate that Olostep API key is available."""
    if not OLOSTEP_API_KEY:
        raise OlostepError(
            "OLOSTEP_API_KEY is not set. Add it to .env and rerun the setup cell."
        )
    return OLOSTEP_API_KEY


def get_olostep_client() -> Olostep:
    """Create and return an Olostep client instance."""
    return Olostep(api_key=require_olostep_key())


def sdk_result_to_dict(result: Any) -> dict:
    """Convert SDK response objects to standard Python dictionaries."""
    if hasattr(result, "model_dump"):
        return result.model_dump()
    elif hasattr(result, "__dict__"):
        return result.__dict__
    return result


def compact_json(data: Any) -> str:
    """Convert data to compact JSON string for efficient logging."""
    return json.dumps(data, separators=(",", ":"), default=str)


def current_date_context() -> str:
    """Return the current date as context for agents."""
    return datetime.now().strftime("%B %d, %Y")


def current_year_context() -> str:
    """Return the current year as context for agents."""
    return str(datetime.now().year)


# ============================================================================
# SECTION 2.5: URL VALIDATION
# ============================================================================


async def validate_url(url: str, timeout: float = 20) -> tuple[bool, str]:
    """
    Validate a URL for proper formatting and HTTP accessibility.
    
    Args:
        url: The URL to validate
        timeout: Maximum time to wait for response (default 20 seconds)
        
    Returns:
        Tuple of (is_valid, error_message)
        - is_valid: True if URL is properly formatted and returns status < 400
        - error_message: Empty string if valid, otherwise description of the issue
    """
    # Check if URL is properly formatted
    if not validators.url(url):
        return False, "Invalid URL format"
    
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.head(url, follow_redirects=True)
            if response.status_code >= 400:
                return False, f"HTTP {response.status_code}"
            return True, ""
    except asyncio.TimeoutError:
        return False, "Timeout (>20s)"
    except httpx.HTTPError as e:
        return False, f"Connection error: {type(e).__name__}"
    except Exception as e:
        return False, f"Error: {type(e).__name__}"


def extract_urls_from_markdown(markdown: str) -> list[tuple[str, int]]:
    """
    Extract all URLs from markdown content.
    
    Returns list of (url, line_number) tuples where URLs appear in the text.
    Handles markdown links [text](url) and plain URLs in bullet points.
    """
    urls = []
    
    # Pattern 1: Markdown links [text](url)
    markdown_link_pattern = r'\[([^\]]+)\]\((https?://[^)]+)\)'
    for match in re.finditer(markdown_link_pattern, markdown):
        url = match.group(2)
        line_num = markdown[:match.start()].count('\n') + 1
        urls.append((url, line_num))
    
    # Pattern 2: Plain URLs in text or bullets
    plain_url_pattern = r'(https?://[^\s\)\]\*]+)'
    for match in re.finditer(plain_url_pattern, markdown):
        url = match.group(1)
        # Skip if already found in markdown link
        if not any(u[0] == url for u in urls):
            line_num = markdown[:match.start()].count('\n') + 1
            urls.append((url, line_num))
    
    return urls


async def validate_and_mark_urls(markdown: str) -> str:
    """
    Validate all URLs in markdown content and mark invalid ones as "BAD!!".
    
    Returns the modified markdown with bad URLs marked.
    """
    urls = extract_urls_from_markdown(markdown)
    
    if not urls:
        return markdown
    
    print(f"\nValidating {len(urls)} URL(s) found in report...")
    
    # Test all URLs concurrently
    validation_results = {}
    tasks = []
    
    for url, _ in urls:
        if url not in validation_results:  # Skip duplicates
            tasks.append(validate_url(url))
            validation_results[url] = None  # Placeholder
    
    results = await asyncio.gather(*tasks, return_exceptions=True)
    
    # Map results back to URLs
    url_list = [u for u in validation_results.keys()]
    for url, result in zip(url_list, results):
        if isinstance(result, Exception):
            validation_results[url] = (False, str(result))
        else:
            validation_results[url] = result
    
    # Print validation summary
    bad_urls = {url: msg for url, (is_valid, msg) in validation_results.items() if not is_valid}
    good_urls = {url: msg for url, (is_valid, msg) in validation_results.items() if is_valid}
    
    if good_urls:
        print(f"✓ {len(good_urls)} URL(s) validated successfully")
    if bad_urls:
        print(f"✗ {len(bad_urls)} URL(s) failed validation:")
        for url, reason in bad_urls.items():
            print(f"  - {url[:60]}... ({reason})")
    
    # Replace bad URLs with marked versions in markdown
    modified_markdown = markdown
    for url, (is_valid, error_msg) in validation_results.items():
        if not is_valid:
            # Mark the URL as BAD!!
            # Try to replace in markdown links first
            bad_link_pattern = rf'\[([^\]]+)\]\({re.escape(url)}\)'
            replacement = rf'[\1 **BAD!!** ({error_msg})]\({url}\)'
            modified_markdown = re.sub(bad_link_pattern, replacement, modified_markdown)
            
            # Then try plain URLs
            bad_url_pattern = re.escape(url)
            replacement = f'{url} **BAD!!** ({error_msg})'
            modified_markdown = re.sub(bad_url_pattern, replacement, modified_markdown, count=1)
    
    return modified_markdown


def normalize_search_links(links: list[dict]) -> list[dict]:
    """Normalize search results into a simpler format for agents."""
    normalized = []
    for link in links:
        normalized.append(
            {
                "url": link.get("url"),
                "title": link.get("title"),
                "snippet": link.get("snippet"),
                "markdown_content": link.get("markdown_content"),
            }
        )
    return normalized


def slugify_question(question: str, max_length: int = 100) -> str:
    """Convert a question to a URL-friendly slug with a maximum length.
    
    Converts to lowercase, removes special characters, replaces spaces with hyphens,
    and truncates to max_length while trying to preserve complete words.
    
    Args:
        question: The research question to slugify
        max_length: Maximum length for the slug (default 100)
    
    Returns:
        Slugified question string, truncated to max_length
        
    Example:
        "What are the latest developments in AI agents?" -> "latest-developments-ai-agents"
    """
    # Convert to lowercase
    slug = question.lower()
    # Replace spaces with hyphens
    slug = re.sub(r'\s+', '-', slug)
    # Remove special characters, keep only alphanumeric and hyphens
    slug = re.sub(r'[^a-z0-9\-]', '', slug)
    # Remove duplicate hyphens
    slug = re.sub(r'-+', '-', slug)
    # Remove leading/trailing hyphens
    slug = slug.strip('-')
    
    # Truncate to max_length, trying to preserve complete words
    if len(slug) > max_length:
        # Truncate and find the last hyphen within max_length
        truncated = slug[:max_length]
        last_hyphen = truncated.rfind('-')
        if last_hyphen > max_length // 2:  # Only use it if it's reasonably far in
            slug = truncated[:last_hyphen]
        else:
            slug = truncated.rstrip('-')
    
    return slug


async def save_research_report(query: str, report: MarkdownResearchReport) -> Path:
    """Save the research report to the Results directory.
    
    Filename format: YYYY-MM-DD <truncated-slug>.md
    - Date is included for chronological tracking
    - Slug is truncated to 100 chars max to stay well under Windows filename limits (255)
    - The full query is preserved in the report content (in the "Research Query" section)
    
    Args:
        query: The research question
        report: The MarkdownResearchReport object
        
    Returns:
        Path: The full path to the saved file
        
    Raises:
        OSError: If file cannot be written
    """
    # Create Results directory if it doesn't exist
    results_dir = Path("Results")
    results_dir.mkdir(exist_ok=True)
    
    # Generate filename: YYYY-MM-DD <slugified-question>.md
    # Slug is max 100 chars to keep total filename well under Windows 255-char limit
    current_date = datetime.now().strftime("%Y-%m-%d")
    slug = slugify_question(query, max_length=100)
    filename = f"{current_date} {slug}.md"
    filepath = results_dir / filename
    
    # Verify filename is within limits
    if len(filename) > 200:  # Still well under 255 limit, but warn if approaching
        print(f"Warning: Generated filename is {len(filename)} chars (limit: 255)")
    
    # Validate URLs in the report
    validated_report = await validate_and_mark_urls(report.markdown_report)
    
    # Prepend the query to the report for context
    full_content = f"# Research Query\n\n{query}\n\n---\n\n{validated_report}"
    
    # Save the report with error handling
    try:
        filepath.write_text(full_content, encoding="utf-8")
    except OSError as e:
        print(f"Error saving file: {e}")
        print(f"Filename: {filename} ({len(filename)} chars)")
        raise
    
    return filepath


# ============================================================================
# SECTION 3: OLOSTEP TOOL FUNCTIONS
# ============================================================================


@function_tool
async def answer_query(query: str) -> str:
    """Answer a natural-language research query using Olostep Answer API."""
    try:
        with custom_span("olostep.answer_query", {"query": query}):
            result = get_olostep_client().answers.create(task=query)
            return compact_json(sdk_result_to_dict(result))
    except Exception as exc:
        raise OlostepError(f"Olostep Answer API failed: {exc}") from exc


@function_tool
async def search_web(query: str, limit: int = 8) -> str:
    """Search the web using Olostep Search and return normalized results."""
    try:
        with custom_span("olostep.search_web", {"query": query, "limit": limit}):
            search = get_olostep_client().searches.create(
                query=query,
                limit=limit,
            )

            data = sdk_result_to_dict(search)

            return compact_json(
                {
                    "query": query,
                    "results": normalize_search_links(data.get("links", [])),
                }
            )
    except Exception as exc:
        raise OlostepError(f"Olostep Search API failed: {exc}") from exc


@function_tool
async def search_with_scrape(query: str, limit: int = 5) -> str:
    """Search the web and scrape each returned link using Olostep Search with Scrape."""
    scrape_options = {
        "formats": ["markdown"],
        "timeout": 25,
    }

    try:
        with custom_span(
            "olostep.search_with_scrape",
            {
                "query": query,
                "limit": limit,
                "scrape_options": scrape_options,
            },
        ):
            search = get_olostep_client().searches.create(
                query=query,
                limit=limit,
                scrape_options=scrape_options,
            )

            data = sdk_result_to_dict(search)

            return compact_json(
                {
                    "query": query,
                    "results": normalize_search_links(data.get("links", [])),
                }
            )
    except Exception as exc:
        raise OlostepError(f"Olostep Search with Scrape failed: {exc}") from exc


@function_tool
async def scrape_url(url: str) -> str:
    """Scrape one URL with Olostep and return compact page content."""
    try:
        with custom_span(
            "olostep.scrape_url",
            {
                "url": url,
                "formats": ["markdown"],
            },
        ):
            scrape = get_olostep_client().scrapes.create(
                url=url,
                formats=["markdown"],
            )

            return compact_json(
                {
                    "url": url,
                    "scrape": sdk_result_to_dict(scrape),
                }
            )
    except Exception as exc:
        raise OlostepError(f"Olostep Scrape API failed: {exc}") from exc


# ============================================================================
# SECTION 4: SPECIALIST AGENTS
# ============================================================================


# Judge Agent: Evaluates answer quality
judge_agent = Agent(
    name="Judge agent",
    model=MODEL,
    instructions=(
        "You judge whether the provided answer is good enough for the original research question. "
        "Reward direct, specific, source-backed answers. Reject vague, stale, or unsupported answers. "
        "Be strict: is_good_enough must be true only when score >= 0.85 and the evidence directly answers "
        "the question with concrete source content, topic-specific detail, and appropriate recency. "
        "For current events, product status, policies, pricing, or factual claims that may change, require recent "
        "primary or highly reputable sources. Do not mark evidence sufficient if any critical gap remains. "
        "Calibrate scores this way: 0.85-1.0 means sufficient to stop with strong source support and no critical gaps; "
        "0.75-0.84 means strong but still missing one important source, detail, recency check, or coverage area; "
        "0.50-0.74 means relevant partial evidence that needs more research; 0.25-0.49 means thin, vague, stale, "
        "or weakly related evidence; below 0.25 is only for empty, unusable, or mostly unrelated evidence. "
        "Do not mark evidence sufficient just because it is plausible or directionally correct. "
        "Return only the structured judgment."
    ),
    output_type=Judgment,
)

# Analyst Agent: Writes the final report
analyst_agent = Agent(
    name="Analyst agent",
    model=MODEL,
    instructions=(
        "You write a proper Markdown research report from the evidence. "
        "Write for a professional reader who wants a clear, polished research brief on any topic. "
        "Adapt the report to the user's question. The markdown_report must be substantial, easy to scan, and use these general sections only: "
        "Executive Summary, Key Findings, Context, Evidence Review, Detailed Analysis, Implications, Source Notes, and References. "
        "If the topic is event-driven, include timeline details inside Context or Detailed Analysis instead of adding a separate Timeline section. "
        "If the topic is comparative, include a compact comparison table inside Detailed Analysis. "
        "Do not include sections titled Limitations, Next Steps, Recommendations, or Action Items. "
        "Avoid bare caveats like 'I relied on...'. Instead, integrate source quality naturally in Source Notes. "
        "Use short paragraphs, bullets where helpful, and citations as Markdown links or URL bullets. "
        "Add enough context that a non-expert reader understands the issue, why it matters, and what evidence supports it. "
        "Do not use emoji, return-arrow symbols, backlink icons, or decorative icons anywhere in the report. "
        "In References, list only plain Markdown bullets or numbered items with the source name and URL. "
        "Return only the structured report."
    ),
    output_type=MarkdownResearchReport,
)

# Convert agents to tools for the manager
judge_tool = judge_agent.as_tool(
    tool_name="judge_answer_quality",
    tool_description="Judge whether an answer or evidence is good enough for the original research question.",
)

analyst_tool = analyst_agent.as_tool(
    tool_name="write_markdown_research_report",
    tool_description="Write the final structured Markdown research report from the gathered evidence.",
)


# ============================================================================
# SECTION 5: MANAGER AGENT
# ============================================================================


manager_agent = Agent(
    name="Manager research agent",
    model=MODEL,
    instructions=(
        f"Current date: {current_date_context()}\n"
        f"Current year: {current_year_context()}\n\n"
        "You are the orchestrator for a multi-agent research assistant. You must manage the workflow, "
        "not answer from your own memory. Follow this policy exactly:\n"
        "1. Always call answer_query first to get a simple initial answer for the user's question.\n"
        "2. Immediately call judge_answer_quality on the original question plus the answer_query result. "
        "If the judge returns is_good_enough=true and score >= 0.85, stop researching and call "
        "write_markdown_research_report with the question, answer result, and judgment.\n"
        "3. If the first judgment is weak, call search_with_scrape for the original question. "
        "Immediately call judge_answer_quality again on the original question plus the answer_query result, "
        "first judgment, and search_with_scrape result. If this second judge returns is_good_enough=true "
        "and score >= 0.85, stop researching and call write_markdown_research_report with all evidence.\n"
        "4. If the second judgment is still weak, do not call the judge again. Run multiple targeted "
        "search_web calls first, using the judge's missing_information to form the searches. Inspect the "
        "search results, choose at least the top 3 relevant source URLs most likely to answer the missing "
        "points, then call scrape_url on each of those top 3 pages. Scrape more than 3 only if clearly needed.\n"
        "5. Call write_markdown_research_report exactly once at the end, using every answer, judgment, "
        "search result, and scraped page. The analyst must produce the final MarkdownResearchReport.\n"
        "6. All citations and references must be valid URLs that return HTTP response codes under 400.\n"
        "7. Return only the final MarkdownResearchReport. Do not return a casual chat answer, tool transcript, or plan."
    ),
    tools=[
        answer_query,
        judge_tool,
        search_with_scrape,
        search_web,
        scrape_url,
        analyst_tool,
    ],
    output_type=MarkdownResearchReport,
)


# ============================================================================
# SECTION 6: MAIN EXECUTION FUNCTION
# ============================================================================


def openai_trace_url(trace_id: str) -> str:
    """Generate OpenAI trace viewer URL for debugging."""
    return f"https://platform.openai.com/logs/trace?trace_id={trace_id}"


async def run_research_assistant(query: str) -> MarkdownResearchReport:
    """Run the multi-agent research assistant workflow.

    Args:
        query: The research question to investigate.

    Returns:
        MarkdownResearchReport: The final research report.

    Raises:
        RuntimeError: If API keys are not configured.
    """
    if not OPENAI_API_KEY:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Add it to .env and rerun the setup."
        )
    require_olostep_key()

    # Generate trace ID for debugging
    trace_id = gen_trace_id()
    trace_url = openai_trace_url(trace_id)
    print(f"OpenAI trace ID: {trace_id}")
    print(f"OpenAI trace URL: {trace_url}\n")

    # Build the prompt for the manager agent
    # Keep it brief - detailed workflow is already in manager_agent.instructions above
    prompt = f"Research Question: {query}"

    # Execute the workflow with tracing
    with trace(
        workflow_name="multi_agent_research_assistant_olostep",
        trace_id=trace_id,
        metadata={
            "query": query,
            "notebook": "multi_agent_research_assistant_openai_agents_olostep",
        },
    ):
        with custom_span("manager.run", {"query": query}):
            result = await Runner.run(manager_agent, prompt, max_turns=30)

    flush_traces()
    print("Trace flushed. Open the URL above to inspect manager, specialist agents, tools, and Olostep spans.\n")

    return result.final_output
