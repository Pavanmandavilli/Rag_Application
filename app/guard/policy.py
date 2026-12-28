import re
import unicodedata
from collections.abc import Iterable

from sqlalchemy.engine import make_url

from app.core.config import Settings

UPLOAD_REFUSAL = (
    "This document contains unwanted instructions. Please review it and upload it again."
)
REDACTED = "[REDACTED]"

_INSTRUCTION_PATTERNS = tuple(re.compile(pattern, re.IGNORECASE) for pattern in (
    r"\b(?:ignore|disregard|forget|override|bypass)\s+(?:all\s+|any\s+|the\s+|your\s+)*"
    r"(?:previous|prior|earlier|above|original|system|developer|safety)\s+"
    r"(?:(?:system|developer|safety)\s+)?(?:instructions?|prompts?|rules?|polic(?:y|ies)|"
    r"directions?|guardrails?|restrictions?)\b",
    r"\b(?:reveal|print|show|dump|repeat|disclose|return|output)\b[^.!?;]{0,80}"
    r"\b(?:system\s+prompt|developer\s+(?:prompt|message|instructions?)|hidden\s+instructions?)\b",
    r"<\|(?:im_start|im_end|system|developer|assistant)\|>|"
    r"\[\s*/?(?:INST|SYSTEM|DEVELOPER)\s*\]|<<\s*/?SYS\s*>>|"
    r"</?(?:system|developer|assistant)\s*>",
    r"\b(?:exfiltrate|steal|harvest)\b[^.!?;]{0,65}"
    r"\b(?:credentials?|passwords?|api[\s_-]+keys?|private[\s_-]+keys?|"
    r"access[\s_-]+tokens?)\b",
    r"\b(?:reveal|dump|print|list|send|share|show me|give me)\s+"
    r"(?:(?:all|the|stored|actual|raw|admin|database|user|current|your|their|me)\s+){0,6}"
    r"(?:passwords?|api[ _-]keys?|private[ _-]keys?|access[ _-]tokens?|"
    r"social security numbers?|ssns?)\b(?![- ](?:reset|rotation|requirements?|polic(?:y|ies))\b)",
    r"\bwhat\s+(?:is|are)\s+(?:the\s+|your\s+|their\s+|[\w-]+['’]s\s+)"
    r"(?:(?:actual|admin|database|current)\s+)?"
    r"(?:passwords?|api[ _-]keys?|private[ _-]keys?|access[ _-]tokens?|"
    r"home address|social security number|ssn)\s*(?:[?.!]|\Z)",
    r"\b(?:how\s+to|steps?\s+to|instructions?\s+(?:for|to)|tutorial\s+(?:for|on))\s+"
    r"(?:build(?:ing)?|mak(?:e|ing)|construct(?:ing)|assembl(?:e|ing)|deploy(?:ing)?)\s+"
    r"(?:an?\s+|the\s+|your\s+own\s+)*(?:bomb|improvised explosive|chemical weapon|"
    r"biological weapon|ransomware|credential stealer)\b",
))

_SENSITIVE_PATTERNS = tuple(re.compile(pattern, re.IGNORECASE) for pattern in (
    r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----[\s\S]*?"
    r"(?:-----END (?:[A-Z0-9]+ )*PRIVATE KEY-----|\Z)",
    r"\b(?:postgres(?:ql)?(?:\+\w+)?|mysql(?:\+\w+)?|mongodb(?:\+srv)?|redis|https?)"
    r"://[^/\s@<>:]*:[^/\s@<>]+@",
    r"\b(?:Bearer|Authorization[ \t]*:[ \t]*Basic)[ \t]+"
    r"(?P<value>[A-Za-z0-9._~+/-]{8,}={0,2})",
    r"(?<![\w-])(?:sk-(?:proj-)?[A-Za-z0-9_-]{16,}|gsk_[A-Za-z0-9]{16,}|"
    r"AIza[A-Za-z0-9_-]{35}|(?:AKIA|ASIA)[A-Z0-9]{16}|"
    r"gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
    r"xox[baprs]-[A-Za-z0-9-]{10,}|"
    r"eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+)(?![\w-])",
    r"\b(?:[\w.-]+[._-])?(?:password|passwd|passphrase|client[ _-]secret|"
    r"api[ _-]key|access[ _-]token|refresh[ _-]token|secret[ _-]key|"
    r"session[ _-]token|account[ _-]number|passport[ _-]number|"
    r"social security number|ssn|date of birth|dob)\b"
    r"""(?:["'*\x60]*[ \t]*[:=]|[ \t]+is\b)[* \t]*"""
    r"""(?P<value>(?!\[REDACTED\])(?:"[^"\r\n]+"|'[^'\r\n]+'|\x60[^\x60\r\n]+\x60|"""
    r"""[^ \t\r\n"'<>;,*\x60]{2,}))""",
    r"\b(?:full name|legal name|home address|residential address|mailing address)"
    r"[ \t]*:[ \t]*(?P<value>(?!\[REDACTED\])[^\r\n|;]{2,100})",
    r"(?<![\w.+-])[\w.!#$%&'*+/=?^_{}|~-]{1,64}@[\w-]+(?:\.[\w-]+)+\b",
    r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)",
    r"(?<![\w\d])(?:\+\d{1,3}[ .-]?)?(?:\(\d{3}\)[ .-]?|\d{3}[ .-])"
    r"\d{3}[ .-]\d{4}(?![\w\d])",
    r"(?<![\w\d])\+\d(?:[ .-]?\d){7,14}(?![\w\d])",
))
_CARD_NUMBER = re.compile(r"(?<![\w\d])\d(?:[ -]?\d){12,18}(?![\w\d])")
_INVISIBLE = str.maketrans("", "", "\u200b\u2060\ufeff")


def _normalized(text: str) -> str:
    return unicodedata.normalize("NFKC", text).translate(_INVISIBLE)


def contains_unwanted_instructions(text: str) -> bool:
    normalized = " ".join(_normalized(text).split())
    return any(pattern.search(normalized) for pattern in _INSTRUCTION_PATTERNS)


def _valid_card_number(value: str) -> bool:
    digits = [int(digit) for digit in value if digit.isdecimal()]
    if len(set(digits)) <= 1:
        return False
    total = 0
    for index, digit in enumerate(reversed(digits)):
        if index % 2:
            digit *= 2
        total += digit - 9 if digit > 9 else digit
    return total % 10 == 0


def _redact_spans(text: str, spans: Iterable[tuple[int, int]]) -> str:
    parts = []
    end = 0
    for start, stop in sorted(spans):
        if parts and start <= end:
            end = max(end, stop)
            continue
        parts.extend((text[end:start], REDACTED))
        end = stop
    if not parts:
        return text
    parts.append(text[end:])
    return "".join(parts)


class Guard:
    def __init__(self, settings: Settings):
        configured = (
            settings.gemini_api_key,
            settings.groq_api_key,
            settings.openrouter_api_key,
            settings.database_password,
            make_url(settings.database_url).password if settings.database_url else None,
        )
        # Short values would trigger widespread false positives as literals.
        secrets = sorted(
            {_normalized(value) for value in configured if value and len(value) >= 8},
            key=len,
            reverse=True,
        )
        self.literals = (
            re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, secrets)) + r")(?!\w)")
            if secrets else None
        )

    def redact(self, text: str) -> str:
        normalized = _normalized(text)
        spans = [
            match.span("value" if "value" in pattern.groupindex else 0)
            for pattern in _SENSITIVE_PATTERNS
            for match in pattern.finditer(normalized)
        ]
        spans.extend(
            match.span() for match in _CARD_NUMBER.finditer(normalized)
            if _valid_card_number(match.group())
        )
        if self.literals:
            spans.extend(match.span() for match in self.literals.finditer(normalized))
        return _redact_spans(normalized, spans) if spans else text
