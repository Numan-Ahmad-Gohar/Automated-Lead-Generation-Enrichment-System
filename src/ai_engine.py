"""
src/ai_engine.py
================
LLM-powered enrichment engine for lead data.

Supports two providers (auto-selected based on which API key is present
in the environment):
    - OpenAI   (gpt-4o-mini by default)
    - Anthropic Claude (claude-3-haiku by default)

For each lead the engine returns a structured JSON object:
    {
        "summary":    "2-sentence description of what the company does.",
        "pain_point": "A likely pain point or business challenge they face.",
        "cold_email": "A hyper-personalised cold outreach email draft."
    }

Safety features:
    - Token guard: long `about_text` is truncated before sending.
    - Tenacity retry: retries up to 3x on transient API errors.
    - Graceful fallback: returns empty strings on unrecoverable failure.
"""

import json
import logging
import os
from typing import TypedDict

import tiktoken
from dotenv import load_dotenv
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

load_dotenv()

log = logging.getLogger("lead_gen.ai_engine")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")

OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
ANTHROPIC_MODEL: str = os.getenv("ANTHROPIC_MODEL", "claude-3-haiku-20240307")

# Maximum tokens to send for `about_text` — keeps costs predictable
MAX_ABOUT_TOKENS: int = 400

# ---------------------------------------------------------------------------
# Response type
# ---------------------------------------------------------------------------

class EnrichedLead(TypedDict):
    """Structured output returned for every enriched lead."""
    summary: str
    pain_point: str
    cold_email: str


_EMPTY_RESULT: EnrichedLead = {
    "summary": "",
    "pain_point": "",
    "cold_email": "",
}

# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """You are an expert B2B sales strategist and copywriter.
Your job is to analyse a company description and return a JSON object with
exactly three keys:

  "summary"    — Exactly 2 sentences describing what the company does,
                 written in plain English for a non-technical audience.
  "pain_point" — One concise sentence naming the most likely operational
                 or strategic pain point this company faces right now.
  "cold_email" — A short (≤120 words), hyper-personalised cold outreach
                 email from a freelance AI consultant. Reference the
                 company's actual work and pain point. Avoid generic
                 openers like "I hope this finds you well."

Return ONLY valid JSON. No markdown fences, no extra keys, no commentary."""


def _build_user_message(company_name: str, about_text: str) -> str:
    """
    Construct the user message for the LLM prompt.

    Parameters
    ----------
    company_name : str
        Name of the company being analysed.
    about_text : str
        Raw "about" or description text scraped from the company listing.

    Returns
    -------
    str
        A formatted prompt string ready for the LLM.
    """
    return (
        f"Company name: {company_name}\n\n"
        f"Company description:\n{about_text}\n\n"
        "Return the JSON object now."
    )


# ---------------------------------------------------------------------------
# Token guard
# ---------------------------------------------------------------------------

def _truncate_to_token_limit(text: str, max_tokens: int = MAX_ABOUT_TOKENS) -> str:
    """
    Truncate ``text`` so it does not exceed ``max_tokens`` tokens.

    Uses the ``cl100k_base`` encoding (compatible with GPT-4 and Claude).

    Parameters
    ----------
    text : str
        Input text to truncate.
    max_tokens : int
        Maximum allowed token count.

    Returns
    -------
    str
        Truncated (or original, if within limit) text.
    """
    try:
        enc = tiktoken.get_encoding("cl100k_base")
        tokens = enc.encode(text)
        if len(tokens) <= max_tokens:
            return text
        log.debug("Truncating about_text from %d → %d tokens.", len(tokens), max_tokens)
        return enc.decode(tokens[:max_tokens])
    except Exception:
        # tiktoken failure is non-critical — use character-level fallback
        return text[:max_tokens * 4]


# ---------------------------------------------------------------------------
# JSON parser
# ---------------------------------------------------------------------------

def _parse_llm_json(raw: str, company_name: str) -> EnrichedLead:
    """
    Parse and validate the raw JSON string returned by the LLM.

    Parameters
    ----------
    raw : str
        Raw string response from the LLM.
    company_name : str
        Used in warning messages for easier debugging.

    Returns
    -------
    EnrichedLead
        A fully populated enrichment dict, or ``_EMPTY_RESULT`` on failure.
    """
    try:
        # Strip accidental markdown fences the model might still add
        clean = raw.strip().strip("```json").strip("```").strip()
        data: dict = json.loads(clean)
        return EnrichedLead(
            summary=data.get("summary", ""),
            pain_point=data.get("pain_point", ""),
            cold_email=data.get("cold_email", ""),
        )
    except (json.JSONDecodeError, KeyError) as exc:
        log.warning("Failed to parse LLM JSON for '%s': %s | raw=%r", company_name, exc, raw[:200])
        return _EMPTY_RESULT


# ---------------------------------------------------------------------------
# OpenAI provider
# ---------------------------------------------------------------------------

@retry(
    retry=retry_if_exception_type(Exception),
    wait=wait_exponential(multiplier=1, min=3, max=20),
    stop=stop_after_attempt(3),
    reraise=True,
)
def _call_openai(company_name: str, about_text: str) -> EnrichedLead:
    """
    Call the OpenAI Chat Completions API and return structured lead data.

    Parameters
    ----------
    company_name : str
        Name of the company (used in the prompt).
    about_text : str
        Truncated company description text.

    Returns
    -------
    EnrichedLead
        Parsed enrichment result.

    Raises
    ------
    Exception
        Propagated after 3 Tenacity retries.
    """
    from openai import OpenAI  # lazy import — only if provider is active

    client = OpenAI(api_key=OPENAI_API_KEY)
    log.debug("Calling OpenAI (%s) for '%s' ...", OPENAI_MODEL, company_name)

    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": _build_user_message(company_name, about_text)},
        ],
        temperature=0.7,
        max_tokens=600,
    )

    raw = response.choices[0].message.content or ""
    return _parse_llm_json(raw, company_name)


# ---------------------------------------------------------------------------
# Anthropic provider
# ---------------------------------------------------------------------------

@retry(
    retry=retry_if_exception_type(Exception),
    wait=wait_exponential(multiplier=1, min=3, max=20),
    stop=stop_after_attempt(3),
    reraise=True,
)
def _call_anthropic(company_name: str, about_text: str) -> EnrichedLead:
    """
    Call the Anthropic Messages API and return structured lead data.

    Parameters
    ----------
    company_name : str
        Name of the company (used in the prompt).
    about_text : str
        Truncated company description text.

    Returns
    -------
    EnrichedLead
        Parsed enrichment result.

    Raises
    ------
    Exception
        Propagated after 3 Tenacity retries.
    """
    import anthropic  # lazy import — only if provider is active

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    log.debug("Calling Anthropic (%s) for '%s' ...", ANTHROPIC_MODEL, company_name)

    message = client.messages.create(
        model=ANTHROPIC_MODEL,
        max_tokens=600,
        system=_SYSTEM_PROMPT,
        messages=[
            {"role": "user", "content": _build_user_message(company_name, about_text)},
        ],
    )

    raw = message.content[0].text if message.content else ""
    return _parse_llm_json(raw, company_name)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def enrich_lead(company_name: str, about_text: str) -> EnrichedLead:
    """
    Enrich a single lead using the configured LLM provider.

    Automatically selects OpenAI if ``OPENAI_API_KEY`` is set, otherwise
    falls back to Anthropic. Returns ``_EMPTY_RESULT`` if neither key is
    configured or if all retries are exhausted.

    Parameters
    ----------
    company_name : str
        Human-readable company name (e.g. ``"Acme Corp"``).
    about_text : str
        Raw description text scraped from the company's listing.
        Will be automatically truncated to ``MAX_ABOUT_TOKENS`` tokens.

    Returns
    -------
    EnrichedLead
        A TypedDict with keys: ``summary``, ``pain_point``, ``cold_email``.

    Example
    -------
    >>> from src.ai_engine import enrich_lead
    >>> result = enrich_lead("Acme Corp", "We build cloud-native CRMs for SMBs...")
    >>> print(result["cold_email"])
    """
    if not OPENAI_API_KEY and not ANTHROPIC_API_KEY:
        log.error(
            "No LLM API key found. Set OPENAI_API_KEY or ANTHROPIC_API_KEY in your .env file."
        )
        return _EMPTY_RESULT

    safe_text = _truncate_to_token_limit(about_text)

    try:
        if OPENAI_API_KEY:
            log.info("Enriching '%s' via OpenAI ...", company_name)
            return _call_openai(company_name, safe_text)
        else:
            log.info("Enriching '%s' via Anthropic ...", company_name)
            return _call_anthropic(company_name, safe_text)

    except Exception as exc:
        log.exception("All retries exhausted for '%s': %s", company_name, exc)
        return _EMPTY_RESULT
