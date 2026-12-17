
"""Optimized 5-agent Content Crew AI pipeline."""

from __future__ import annotations

import os
import re
import logging
from pathlib import Path
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

# ==========================================
# VERCEL STORAGE CONFIGURATION
# ==========================================

if os.getenv("VERCEL"):
    os.environ["HOME"] = "/tmp"
    os.environ["CREWAI_STORAGE_DIR"] = "/tmp/crewai"
    os.environ["XDG_DATA_HOME"] = "/tmp/.local/share"
    os.environ["XDG_CONFIG_HOME"] = "/tmp/.config"
    os.environ["XDG_CACHE_HOME"] = "/tmp/.cache"

    for folder in [
        "/tmp/crewai",
        "/tmp/.local/share",
        "/tmp/.config",
        "/tmp/.cache",
    ]:
        Path(folder).mkdir(parents=True, exist_ok=True)


# ==========================================
# CONFIGURATION
# ==========================================

MAX_TOPIC_LENGTH = 200

DEFAULT_MODEL = "groq/openai/gpt-oss-20b"

MAX_OUTPUT_TOKENS = 2048


def has_api_key():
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
        raise ValueError("Please enter a topic.")

    if len(topic) > MAX_TOPIC_LENGTH:
        raise ValueError("Topic is too long.")

    if has_api_key():
        sections = _run_crewai(topic)
        mode = "live"
    else:
        sections = _demo_sections(topic)
        mode = "demo"

    return {
        "topic": topic,
        "mode": mode,
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(timespec="seconds"),
        "report": _assemble_report(topic, sections),
        **sections,
    }


# ==========================================
# RATE LIMIT ERROR HELPER
# ==========================================

def _rate_limit_message(error: Exception) -> str:

    message = str(error)

    match = re.search(
        r"try again in ([\d.]+)s",
        message,
        re.IGNORECASE,
    )

    if match:
        seconds = round(float(match.group(1))) + 3

        return (
            "Groq API rate limit reached. "
            f"Please wait approximately {seconds} seconds "
            "before generating again. "
            "Your API quota is shared across requests."
        )

    return (
        "Groq API rate limit reached. "
        "Please wait before trying again."
    )


def _is_rate_limit(error: Exception) -> bool:

    message = str(error).lower()

    return any(
        word in message
        for word in [
            "ratelimit",
            "rate limit",
            "rate_limit_exceeded",
            "tokens per minute",
            "tpm",
            "429",
        ]
    )


# ==========================================
# LIVE MODE - FIVE AI AGENTS
# ==========================================

def _run_crewai(topic: str) -> dict:

    from crewai import LLM, Agent, Crew, Process, Task

    model_name = os.getenv(
        "MODEL_NAME",
        DEFAULT_MODEL,
    ).strip()

    # Use the configured Groq model.
    llm = LLM(
    model=model_name,
    temperature=0.6,
    max_tokens=MAX_OUTPUT_TOKENS,
    reasoning_effort="low",
)

    # --------------------------------------
    # AGENT 1: RESEARCHER
    # --------------------------------------

    researcher = Agent(
        role="AI Research Analyst",
        goal="Find the most important information about the topic.",
        backstory=(
            "You are an analytical researcher. "
            "You identify useful facts, benefits and challenges."
        ),
        llm=llm,
        allow_delegation=False,
        verbose=False,
        max_iter=1,
    )

    # --------------------------------------
    # AGENT 2: STRATEGIST
    # --------------------------------------

    strategist = Agent(
        role="Content Strategist",
        goal="Create a focused and engaging content outline.",
        backstory=(
            "You organize research into clear content structures "
            "for the intended audience."
        ),
        llm=llm,
        allow_delegation=False,
        verbose=False,
        max_iter=1,
    )

    # --------------------------------------
    # AGENT 3: WRITER
    # --------------------------------------

    writer = Agent(
        role="Professional Content Writer",
        goal="Create an informative and engaging article.",
        backstory=(
            "You write natural, clear and well-structured articles "
            "that readers can easily understand."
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
        goal="Review content quality and identify unsupported claims.",
        backstory=(
            "You are a careful editor specializing in grammar, "
            "clarity and factual consistency."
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
            "You specialize in search-friendly titles, "
            "descriptions and relevant keywords."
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
            f"Research this topic: {topic}\n\n"
            "Provide exactly 4 important findings. "
            "Include benefits, challenges and useful examples. "
            "Do not invent statistics. "
            "Use short bullet points. "
            "Maximum 100 words."
        ),
        expected_output=(
            "Four concise research findings."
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
            "Identify the target audience, content angle "
            "and exactly 4 article headings. "
            "Maximum 80 words."
        ),
        expected_output=(
            "Target audience, content angle and four headings."
        ),
        agent=strategist,
        context=[research_task],
    )

    # ======================================
    # TASK 3: WRITING
    # ======================================

    writing_task = Task(
        description=(
            f"Write an article about: {topic}\n\n"
            "Follow the research and content outline. "
            "Include an introduction, 3 main headings "
            "and a conclusion. "
            "Write approximately 250-300 words. "
            "Avoid repetition and unsupported statistics."
        ),
        expected_output=(
            "Complete Markdown article with title, headings "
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
            "Review the article for grammar, clarity and consistency. "
            "Do NOT rewrite the entire article. "
            "Return only:\n"
            "1. Three short editorial observations.\n"
            "2. Up to three fact-check observations.\n"
            "Use Supported or Needs Source labels where appropriate. "
            "Maximum 100 words."
        ),
        expected_output=(
            "Short editorial review and fact-check observations."
        ),
        agent=editor,
        context=[writing_task],
    )

    # ======================================
    # TASK 5: SEO
    # ======================================

    seo_task = Task(
        description=(
            f"Generate SEO metadata for: {topic}\n\n"
            "Provide:\n"
            "1. SEO title under 60 characters.\n"
            "2. Meta description under 160 characters.\n"
            "3. Six relevant keywords.\n"
            "4. Four suggested article headings.\n"
            "Maximum 100 words."
        ),
        expected_output=(
            "SEO title, meta description, six keywords "
            "and four suggested headings."
        ),
        agent=seo,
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
        max_rpm=5,
    )

    try:
        crew.kickoff()

    except Exception as error:

        logger.exception("CrewAI generation failed")

        if _is_rate_limit(error):
            raise RuntimeError(
                _rate_limit_message(error)
            ) from error

        raise

    return {
        "research": _raw(research_task),
        "outline": _raw(strategy_task),
        "article": _raw(writing_task),
        "review": _raw(editing_task),
        "seo": _raw(seo_task),
    }


# ==========================================
# OUTPUT HELPER
# ==========================================

def _raw(task) -> str:

    output = getattr(task, "output", None)

    if output is None:
        return "No output generated."

    return str(
        getattr(output, "raw", output)
    ).strip()


# ==========================================
# DEMO MODE
# ==========================================

def _demo_sections(topic: str) -> dict:

    return {
        "research": (
            f"## Research Findings: {topic}\n\n"
            "- Important industry developments.\n"
            "- Key benefits and opportunities.\n"
            "- Current applications and examples.\n"
            "- Challenges and future possibilities.\n"
            "*Demo mode: Live AI research requires an API key.*"
        ),

        "outline": (
            f"## Content Strategy: {topic}\n\n"
            "**Audience:** Students and professionals.\n"
            "**Angle:** Practical benefits and future opportunities.\n\n"
            "1. Introduction\n"
            "2. Current Applications\n"
            "3. Benefits and Challenges\n"
            "4. Future Outlook"
        ),

        "article": (
            f"# {topic}: Opportunities and Future Outlook\n\n"
            "## Introduction\n\n"
            f"{topic} is an important subject with growing relevance. "
            "Understanding its applications helps people make informed decisions.\n\n"
            "## Current Applications\n\n"
            "Different organizations explore new approaches to improve "
            "workflows, solve problems and support better decisions.\n\n"
            "## Benefits and Challenges\n\n"
            "Innovation and efficiency create opportunities. However, "
            "responsible implementation, privacy and quality remain important.\n\n"
            "## Future Outlook\n\n"
            "Continuous improvement, learning and responsible adoption "
            "will shape future developments.\n\n"
            "## Conclusion\n\n"
            f"{topic} offers opportunities when applied thoughtfully."
        ),

        "review": (
            "## Editorial Review\n\n"
            "- Clarity: Good.\n"
            "- Grammar: Reviewed.\n"
            "- Consistency: Maintained.\n\n"
            "## Fact Check\n\n"
            "- General observations: Needs Source.\n"
            "- Specific statistics: Not provided."
        ),

        "seo": (
            f"**SEO Title:** {topic}: Benefits and Future\n\n"
            f"**Meta Description:** Discover {topic}, its applications, "
            "benefits, challenges and future possibilities.\n\n"
            f"**Keywords:** {topic}, innovation, technology, "
            "future trends, analysis, development\n\n"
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
