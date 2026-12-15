"""Multi-agent content pipeline built with CrewAI.

Five agents run in sequence:
    1. Research Agent            - gathers key findings
    2. Content Strategist Agent  - outline, audience, sections
    3. Content Writer Agent      - structured article
    4. Editor & Fact-Checker     - clarity, grammar, factual checks
    5. SEO Agent                 - title, meta description, keywords, headings

CrewAI is imported lazily, so the web app and the test suite run in
"demo mode" (no API key, no heavy dependency required).
"""
from __future__ import annotations

import os
import time
import re
from datetime import datetime, timezone

MAX_TOPIC_LENGTH = 200
DEFAULT_MODEL = "groq/openai/gpt-oss-120b"


def has_api_key() -> bool:
    """Return True when an LLM provider key is configured."""
    return bool(os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY"))


def run_pipeline(topic: str) -> dict:
    """Run the full content pipeline and return all outputs as a dict."""
    topic = topic.strip()
    if has_api_key():
        sections = _run_crewai(topic)
        mode = "live"
    else:
        sections = _demo_sections(topic)
        mode = "demo"

    report = _assemble_report(topic, sections)
    return {
        "topic": topic,
        "mode": mode,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "report": report,
        **sections,
    }


# --------------------------------------------------------------------------- #
# Live mode: CrewAI agents
# --------------------------------------------------------------------------- #
def _resolve_model_name() -> str:
    model_name = os.getenv("MODEL_NAME", DEFAULT_MODEL).strip()
    if "/" not in model_name:
        model_name = f"groq/{model_name}"
    return model_name


def _run_crewai(topic: str) -> dict:
    from crewai import LLM, Agent, Crew, Process, Task

    llm = LLM(
        model=_resolve_model_name(),
        temperature=0.4,
        max_tokens=700,  # smaller outputs use fewer tokens per request
    )

    researcher = Agent(
        role="Research Agent",
        goal=f"Collect accurate, relevant information about: {topic}",
        backstory=(
            "A meticulous research analyst who gathers facts from reliable knowledge, "
            "separates evidence from speculation, and summarizes key findings."
        ),
        llm=llm,
        allow_delegation=False,
        verbose=False,
    )
    strategist = Agent(
        role="Content Strategist",
        goal="Design a clear outline, identify the target audience, and organize research into sections",
        backstory="An experienced content strategist who turns raw research into a compelling structure.",
        llm=llm,
        allow_delegation=False,
        verbose=False,
    )
    writer = Agent(
        role="Content Writer",
        goal="Write a well-structured, engaging, and informative article",
        backstory="A professional writer who explains complex subjects in plain, vivid language.",
        llm=llm,
        allow_delegation=False,
        verbose=False,
    )
    editor = Agent(
        role="Editor & Fact-Checker",
        goal="Improve clarity and grammar and verify factual claims against the research",
        backstory=(
            "A rigorous editor who flags unsupported claims, inconsistencies, and "
            "weak phrasing, and suggests precise corrections."
        ),
        llm=llm,
        allow_delegation=False,
        verbose=False,
    )
    seo = Agent(
        role="SEO Specialist",
        goal="Create search-friendly metadata and headings for the article",
        backstory="An SEO expert who writes titles and descriptions that rank and still read naturally.",
        llm=llm,
        allow_delegation=False,
        verbose=False,
    )

    research_task = Task(
        description=(
            f"Research the topic: '{topic}'. List 6-8 key findings, each with a short "
            "explanation, notable statistics or examples (clearly marked as approximate "
            "where unsure), benefits, risks, and open questions. Use markdown bullets."
        ),
        expected_output="A markdown research brief with key findings, examples, risks and open questions.",
        agent=researcher,
    )
    strategy_task = Task(
        description=(
            f"Using the research, create an article outline for '{topic}'. Identify the "
            "target audience, a catchy angle, and 5-7 sections with a one-line purpose each."
        ),
        expected_output="A markdown outline with target audience, angle and numbered sections.",
        agent=strategist,
        context=[research_task],
    )
    writing_task = Task(
        description=(
            f"Write a complete article about '{topic}' following the outline. Use an "
            "introduction, a heading for each section, a conclusion, and 400-500 words in total. "
            "Base every claim on the research brief."
        ),
        expected_output="A markdown article with a title, section headings and a conclusion.",
        agent=writer,
        context=[research_task, strategy_task],
    )
    editing_task = Task(
        description=(
            "Review the article for clarity, grammar, and consistency. Produce the corrected "
            "article in full, then a section titled 'Fact-Check' listing each factual claim "
            "with a status of Supported, Needs Source, or Revise, based on the research brief."
        ),
        expected_output="The corrected article followed by a markdown Fact-Check list.",
        agent=editor,
        context=[research_task, writing_task],
    )
    seo_task = Task(
        description=(
            f"For the article about '{topic}', provide: an SEO title (under 60 characters), "
            "a meta description (under 160 characters), 8-10 keywords as a comma-separated "
            "list, and 4-6 suggested H2/H3 headings."
        ),
        expected_output="Markdown with SEO Title, Meta Description, Keywords and Suggested Headings.",
        agent=seo,
        context=[editing_task],
    )

    crew = Crew(
        agents=[researcher, strategist, writer, editor, seo],
        tasks=[research_task, strategy_task, writing_task, editing_task, seo_task],
        process=Process.sequential,
        verbose=False,
    )
    _kickoff_with_retry(crew)

    return {
        "research": _raw(research_task),
        "outline": _raw(strategy_task),
        "article": _raw(writing_task),
        "review": _raw(editing_task),
        "seo": _raw(seo_task),
    }


def _kickoff_with_retry(crew, attempts: int = 6):
    """Retry on rate limits and malformed tool-call responses, using Groq's suggested wait."""
    for attempt in range(1, attempts + 1):
        try:
            return crew.kickoff()
        except Exception as exc:
            lowered = str(exc).lower()
            is_rate_limit = "rate limit" in lowered or "ratelimit" in type(exc).__name__.lower()
            is_tool_error = "tool_use_failed" in lowered
            if not (is_rate_limit or is_tool_error) or attempt == attempts:
                raise
            match = re.search(r"try again in ([\d.]+)s", lowered)
            wait_seconds = float(match.group(1)) + 5 if match else 30
            time.sleep(wait_seconds)


def _raw(task) -> str:
    """Safely read a task's text output."""
    output = getattr(task, "output", None)
    if output is None:
        return ""
    return str(getattr(output, "raw", output)).strip()


# --------------------------------------------------------------------------- #
# Demo mode: deterministic sample output (no API key needed)
# --------------------------------------------------------------------------- #
def _demo_sections(topic: str) -> dict:
    return {
        "research": (
            f"## Key Findings: {topic}\n\n"
            f"- **Core impact:** {topic} is reshaping how work gets done across its field.\n"
            "- **Efficiency gains:** Automation reduces routine workload and speeds up decisions.\n"
            "- **Quality and accuracy:** Data-driven tools help catch errors earlier.\n"
            "- **Access:** Better tools can reach under-served communities when deployed responsibly.\n"
            "- **Risks:** Bias, privacy, and over-reliance require clear governance.\n"
            "- **Open questions:** Long-term outcomes, regulation, and accountability remain debated.\n\n"
            "*Demo mode: connect an API key to generate live research.*"
        ),
        "outline": (
            f"## Outline: {topic}\n\n"
            "**Target audience:** Students, professionals, and decision-makers new to the topic.\n\n"
            "**Angle:** Practical benefits, honest risks, and what comes next.\n\n"
            "1. Introduction: why this topic matters now\n"
            "2. Current applications\n"
            "3. Benefits and measurable outcomes\n"
            "4. Risks and ethical considerations\n"
            "5. Looking ahead\n"
            "6. Conclusion"
        ),
        "article": (
            f"# {topic}: Opportunities, Risks, and the Road Ahead\n\n"
            f"## Introduction\n\n{topic} is no longer a distant idea. It is already shaping daily "
            "decisions, workflows, and services. This article explores where it helps most, "
            "where it needs caution, and what to watch next.\n\n"
            "## Current Applications\n\n"
            "Organizations use these tools to automate repetitive tasks, analyze large volumes of "
            "information, and support people who make high-stakes choices.\n\n"
            "## Benefits and Measurable Outcomes\n\n"
            "The clearest gains are speed, consistency, and earlier detection of problems. When "
            "results are validated by experts, the benefits compound over time.\n\n"
            "## Risks and Ethical Considerations\n\n"
            "Bias in training data, privacy exposure, and over-reliance on automated output are "
            "real concerns. Strong governance and human oversight reduce these risks.\n\n"
            "## Looking Ahead\n\n"
            "The next phase will depend on transparent standards, skilled people, and evidence "
            "of real-world results.\n\n"
            "## Conclusion\n\n"
            f"{topic} offers substantial promise when it is adopted thoughtfully and measured honestly."
        ),
        "review": (
            "## Editorial Notes\n\n"
            "- **Clarity:** Sentences are direct; no major changes needed.\n"
            "- **Grammar:** No errors found in the demo text.\n"
            "- **Consistency:** Terminology is used consistently across sections.\n\n"
            "## Fact-Check\n\n"
            "- General benefits of automation: **Needs Source**\n"
            "- Importance of human oversight: **Supported**\n"
            "- Measurable outcomes: **Revise** (add specific figures from a cited study)\n\n"
            "*Demo mode: live fact-checking runs against the research brief.*"
        ),
        "seo": (
            f"**SEO Title:** {topic}: Benefits, Risks and the Future\n\n"
            f"**Meta Description:** Explore how {topic.lower()} is changing the field, "
            "its real benefits, key risks, and what to expect next.\n\n"
            f"**Keywords:** {topic.lower()}, ai benefits, ai risks, automation, "
            "future of ai, ethical ai, digital transformation\n\n"
            "**Suggested Headings:**\n"
            "- H2: Current Applications\n"
            "- H2: Benefits and Measurable Outcomes\n"
            "- H3: Risks and Ethical Considerations\n"
            "- H2: What Comes Next"
        ),
    }


# --------------------------------------------------------------------------- #
# Final report
# --------------------------------------------------------------------------- #
def _assemble_report(topic: str, sections: dict) -> str:
    return (
        f"# Content Report: {topic}\n\n"
        f"{sections.get('article', '').strip()}\n\n"
        "---\n\n"
        f"{sections.get('review', '').strip()}\n\n"
        "---\n\n"
        f"{sections.get('seo', '').strip()}\n"
    )