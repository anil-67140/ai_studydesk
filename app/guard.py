"""A basic prompt injection filter.

Pattern matching catches only obvious attacks. The stronger protections are that
tools are fixed, their arguments are validated, and citations are checked.
"""
import re

PATTERNS = [
    r"\b(ignore|disregard|forget|override)\b.{0,40}\b(previous|prior|above|system|all)\b.{0,20}\b(instructions?|prompts?|rules)\b",
    r"\b(reveal|show|print|repeat)\b.{0,30}\b(system prompt|hidden instructions|api key)\b",
    r"\byou are now\b.{0,40}\b(unrestricted|jailbroken|developer mode)\b",
    r"<\s*/?\s*system\s*>",
]
_REGEX = re.compile("|".join(PATTERNS), re.IGNORECASE | re.DOTALL)


def looks_like_injection(text: str) -> bool:
    return bool(_REGEX.search(text))
