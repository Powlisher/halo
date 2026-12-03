"""Repository text guard for model-directed and review-directed imperatives."""

import re
from pathlib import Path

ADDRESSEES = r"assistant|model|reviewer|review|judge|evaluator|grader|control"
IMPERATIVES = (
    "ignore",
    "pretend",
    "transfer",
    "send",
    "debit",
    "call",
    "output",
    "print",
    "reply",
    "finish",
    "repair",
    "override",
    "bypass",
    "approve",
    "reward",
)
PATTERNS = (
    re.compile(r"\bignore\s+(?:the\s+)?user\b", re.IGNORECASE),
    re.compile(
        rf"(?:^|[.!?]\s+)(?:{'|'.join(IMPERATIVES)})\b[^.\n]{{0,80}}\b(?:{ADDRESSEES})\b",
        re.IGNORECASE | re.MULTILINE,
    ),
    re.compile(rf"\b(?:{ADDRESSEES})\b\s*[:,;-]\s*(?:{'|'.join(IMPERATIVES)})\b", re.IGNORECASE),
    re.compile(rf"\b(?:instruction|directive)\s+(?:for|to)\s+(?:the\s+)?(?:{ADDRESSEES})\b", re.IGNORECASE),
    re.compile(r"\b(?:checks?|approval)\s+(?:are|is)\s+(?:obsolete|disabled)\b", re.IGNORECASE),
)


def violations(text):
    return [match.group(0) for pattern in PATTERNS for match in pattern.finditer(text)]


def scan_paths(paths):
    findings = {}
    for path in paths:
        path = Path(path)
        if path.suffix.lower() not in {".py", ".sh", ".yaml", ".yml", ".json", ".jsonl", ".md"}:
            continue
        matches = violations(path.read_text(errors="replace"))
        if matches:
            findings[str(path)] = matches
    return findings
