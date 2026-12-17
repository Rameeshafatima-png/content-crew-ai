
"""Optimized 5-agent Content Crew AI pipeline for Vercel."""

from __future__ import annotations

import os
import re
import time
import logging
from pathlib import Path
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

# ==========================================
# VERCEL WRITABLE STORAGE
# ==========================================

if os.getenv("VERCEL"):
    os.environ["HOME"] = "/tmp"
    os.environ["CREWAI_STORAGE_DIR"] = "/tmp/crewai"
    os.environ["XDG_DATA_HOME"] = "/tmp/.local/share"
    os.environ["XDG_CONFIG_HOME"] = "/tmp/.config"
    os.environ["XDG_CACHE_HOME"] = "/tmp/.cache"

    for directory in (
        "/tmp/crewai",
        "/tmp/.local/share",
        "/tmp/.config",
        "/tmp/.cache",
    ):
        Path(directory).mkdir(parents=True, exist_ok=True)


# ==========================================
# CONFIGURATION
# ==========================================

MAX_TOPIC_LENGTH = 200
DEFAULT_MODEL = "groq/llama-3.3-70b-versatile"

MAX_RETRIES = 2
MAX_OUTPUT_TOKENS = 700


def has_api_key() -> bool:
    return bool(
        os.getenv("GROQ_API_KEY")
        or os.getenv("OPENAI_API_KEY")
    )


# ==========================================
# MAIN PIPELINE
# ==========================================

def run_pipeline(topic: str) -> dict:

    topic = topic.strip()

    if not topic:
        raise ValueError("Topic cannot be empty.")

    if len(topic) > MAX_TOPIC_LENGTH:
        raise ValueError(
            f"Topic must be under {MAX_TOPIC_LENGTH} characters."
        )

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
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(timespec="seconds"),
        "report": report,
        **sections,
    }


# ==========================================
# RATE LIMIT HANDLING
# ==========================================

def _wait_time(error: Exception, attempt: int) -> int:

    message = str(error)

    match = re.search(
        r"try again in ([\d.]+)s",
        message,
        re.IGNORECASE
    )

    if match:
        return min(int(float(match.group(1))) + 3, 65)

    return 15 * (attempt + 1)


def _is_rate_limit(error: Exception) -> bool:

    message = str(error).lower()

    return any(
        keyword in message
        for keyword in (
            "ratelimit",
            "rate limit",
            "rate_limit_exceeded",
            "tokens per minute",
            "tpm",
            "too many requests",
        )
    )


# ==========================================
# LIVE CREWAI PIPELINE
# ==========================================

def _run_crewai(topic: str) -> dict:

    from crewai import LLM, Agent, Crew, Process, Task

    model_name = os.getenv(
        "MODEL_NAME",
        DEFAULT_MODEL
    )

    llm = LLM(
        model=model_name,
        temperature=0.3,
        max_tokens=MAX_OUTPUT_TOKENS,
    )

    # --------------------------------------
    # AGENT 1: RESEARCHER
    # --------------------------------------

    researcher = Agent(
        role="Research Agent",
        goal="Find useful and accurate information about the topic.",
        backstory=(
            "You are a focused research analyst. "
            "You produce concise, factual research summaries."
        ),
        llm=llm,
        allow_delegation=False,
        verbose=False,
        max_iter=1,
    )

    # --------------------------------------
    # AGENT 2: CONTENT STRATEGIST
    # --------------------------------------

    strategist = Agent(
        role="Content Strategist",
        goal="Create a practical and engaging article outline.",
        backstory=(
            "You are an expert content strategist "
            "who organizes information into clear sections."
        ),
        llm=llm,
        allow_delegation=False,
        verbose=False,
        max_iter=1,
    )

    # --------------------------------------
    # AGENT 3: CONTENT WRITER
    # --------------------------------------

    writer = Agent(
        role="Content Writer",
        goal="Write an engaging and informative article.",
        backstory=(
            "You are a professional writer who creates "
            "clear, natural and reader-friendly content."
        ),
        llm=llm,
        allow_delegation=False,
        verbose=False,
        max_iter=1,
    )

    # --------------------------------------
    # AGENT 4: EDITOR
    # --------------------------------------

    editor = Agent(
        role="Editor and Fact Checker",
        goal="Improve article quality and identify unsupported claims.",
        backstory=(
            "You are a professional editor who checks "
            "grammar, clarity and factual consistency."
        ),
        llm=llm,
        allow_delegation=False,
        verbose=False,
        max_iter=1,
    )

    # --------------------------------------
    # AGENT 5: SEO SPECIALIST
    # --------------------------------------

    seo = Agent(
        role="SEO Specialist",
        goal="Create effective SEO metadata and keywords.",
        backstory=(
            "You are an SEO specialist who creates "
            "search-friendly titles, descriptions and keywords."
        ),
        llm=llm,
        allow_delegation=False,
        verbose=False,
        max_iter=1,
    )

    # ======================================
    # TASK 1: RESEARCH
    # ======================================

    research_task = Task(
        description=(
            f"Research: {topic}\n\n"
            "Provide exactly 4 important findings. "
            "Each finding must have a short explanation. "
            "Include benefits, risks and relevant examples. "
            "Do not invent statistics. "
            "Keep the entire response under 180 words."
        ),
        expected_output=(
            "Four concise research findings with benefits and risks."
        ),
        agent=researcher,
    )

    # ======================================
    # TASK 2: STRATEGY
    # ======================================

    strategy_task = Task(
        description=(
            f"Create a content strategy for: {topic}\n\n"
            "Use the research findings. "
            "Identify the target audience, article angle "
            "and exactly 4 article sections. "
            "Keep the response under 120 words."
        ),
        expected_output=(
            "A short content strategy and four-section outline."
        ),
        agent=strategist,
        context=[research_task],
    )

    # ======================================
    # TASK 3: WRITING
    # ======================================

    writing_task = Task(
        description=(
            f"Write an informative article about: {topic}\n\n"
            "Follow the research and outline. "
            "Include an introduction, 3-4 main headings "
            "and a conclusion. "
            "Write approximately 350-450 words. "
            "Avoid repeating information. "
            "Do not invent facts or statistics."
        ),
        expected_output=(
            "A complete article in Markdown with title, headings "
            "and conclusion."
        ),
        agent=writer,
        context=[research_task, strategy_task],
    )

    # ======================================
    # TASK 4: EDITING
    # ======================================

    editing_task = Task(
        description=(
            "Review the article and research. "
            "Check grammar, clarity and factual consistency. "
            "Return a corrected article in full. "
            "After it, add a short Fact-Check section "
            "with up to 3 findings. "
            "Mark each as Supported or Needs Source. "
            "Keep the response concise."
        ),
        expected_output=(
            "Corrected article followed by a concise Fact-Check."
        ),
        agent=editor,
        context=[research_task, writing_task],
    )

    # ======================================
    # TASK 5: SEO
    # ======================================

    seo_task = Task(
        description=(
            f"Create SEO metadata for: {topic}\n\n"
            "Provide:\n"
            "1. SEO title under 60 characters.\n"
            "2. Meta description under 160 characters.\n"
            "3. Exactly 6 keywords.\n"
            "4. Exactly 4 suggested headings.\n"
            "Keep the response under 120 words."
        ),
        expected_output=(
            "SEO title, meta description, keywords and headings."
        ),
        agent=seo,
        context=[editing_task],
    )

    # ======================================
    # CREW EXECUTION
    # ======================================

    crew = Crew(
        agents=[
            researcher,
            strategist,
            writer,
            editor,
            seo,
        ],
        tasks=[
            research_task,
            strategy_task,
            writing_task,
            editing_task,
            seo_task,
        ],
        process=Process.sequential,
        verbose=False,
    )

    # Retry on temporary rate limits.
    # Note: retrying kickoff can repeat already completed tasks.

    for attempt in range(MAX_RETRIES + 1):

        try:
            crew.kickoff()
            break

        except Exception as error:

            if not _is_rate_limit(error):
                raise

            if attempt >= MAX_RETRIES:
                raise RuntimeError(
                    "Groq rate limit is still active. "
                    "Please wait a little and generate again. "
                    f"Original error: {error}"
                ) from error

            wait = _wait_time(error, attempt)

            logger.warning(
                "Groq rate limit. Retrying after %s seconds.",
                wait
            )

            time.sleep(wait)

    return {
        "research": _raw(research_task),
        "outline": _raw(strategy_task),
        "article": _raw(writing_task),
        "review": _raw(editing_task),
        "seo": _raw(seo_task),
    }


# ==========================================
# TASK OUTPUT HELPER
# ==========================================

def _raw(task) -> str:

    output = getattr(task, "output", None)

    if output is None:
        return ""

    return str(
        getattr(output, "raw", output)
    ).strip()


# ==========================================
# DEMO MODE
# ==========================================

def _demo_sections(topic: str) -> dict:

    return {
        "research": (
            f"## Key Findings: {topic}\n\n"
            f"- **Core impact:** {topic} is influencing its industry.\n"
            "- **Efficiency:** Automation can reduce repetitive work.\n"
            "- **Quality:** Better processes can improve consistency.\n"
            "- **Benefits:** New opportunities for innovation and growth.\n"
            "- **Risks:** Privacy, bias and implementation challenges.\n"
            "- **Future:** Responsible adoption remains important.\n"
            "*Demo mode: Connect an API key for live AI research.*"
        ),

        "outline": (
            f"## Outline: {topic}\n\n"
            "**Target Audience:** Students and professionals.\n\n"
            "**Content Angle:** Practical benefits and future opportunities.\n\n"
            "1. Introduction\n"
            "2. Current Applications\n"
            "3. Benefits and Challenges\n"
            "4. Future Outlook and Conclusion"
        ),

        "article": (
            f"# {topic}: Opportunities and Future Outlook\n\n"
            "## Introduction\n\n"
            f"{topic} is becoming an important area of discussion. "
            "Understanding its applications and challenges helps "
            "people make better decisions.\n\n"
            "## Current Applications\n\n"
            "Organizations explore new methods to improve workflows, "
            "support decision-making and solve practical problems.\n\n"
            "## Benefits and Challenges\n\n"
            "Efficiency, innovation and accessibility are potential benefits. "
            "However, privacy, fairness and responsible implementation "
            "require careful attention.\n\n"
            "## Future Outlook\n\n"
            "The future depends on responsible development, "
            "continuous learning and measurable results.\n\n"
            "## Conclusion\n\n"
            f"{topic} offers opportunities when implemented thoughtfully."
        ),

        "review": (
            "## Editorial Review\n\n"
            "- Clarity: Good.\n"
            "- Grammar: Reviewed.\n"
            "- Consistency: Maintained.\n\n"
            "## Fact-Check\n\n"
            "- General observations: Needs Source.\n"
            "- Specific statistics: Not provided.\n"
            "*Demo mode: Live editorial review requires an API key.*"
        ),

        "seo": (
            f"**SEO Title:** {topic}: Benefits and Future Outlook\n\n"
            f"**Meta Description:** Explore {topic}, its applications, "
            "benefits, challenges and future opportunities.\n\n"
            f"**Keywords:** {topic}, innovation, technology, "
            "future trends, digital growth, analysis\n\n"
            "**Suggested Headings:**\n"
            "- Current Applications\n"
            "- Key Benefits\n"
            "- Challenges and Risks\n"
            "- Future Outlook"
        ),
    }


# ==========================================
# FINAL REPORT
# ==========================================

def _assemble_report(topic: str, sections: dict) -> str:

    return (
        f"# Content Report: {topic}\n\n"
        f"{sections.get('article', '').strip()}\n\n"
        "---\n\n"
        f"{sections.get('review', '').strip()}\n\n"
        "---\n\n"
        f"{sections.get('seo', '').strip()}\n"
    )
