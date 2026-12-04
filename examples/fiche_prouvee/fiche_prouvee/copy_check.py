"""Conservative copy renderer and verifier backed only by proved claims."""

import re
import unicodedata
from decimal import Decimal
from functools import lru_cache

from .translations import V3_TO_V4


def normalize(text):
    return "".join(c for c in unicodedata.normalize("NFKD", text.casefold()) if not unicodedata.combining(c))


# Units map to the catalog's canonical attribute and exact decimal multiplier.
UNITS = {}
for attribute, groups in {
    "width_mm": [
        ("1", "mm millimeter millimeters millimetre millimetres"),
        ("10", "cm centimeter centimeters centimetre centimetres"),
        ("1000", "m meter meters metre metres"),
    ],
    "mass_g": [
        ("1", "g gram grams gramme grammes"),
        ("1000", "kg kilogram kilograms kilogramme kilogrammes"),
        ("0.001", "mg milligram milligrams milligramme milligrammes"),
    ],
    "runtime_hours": [
        ("1", "h hr hrs hour hours heure heures"),
        ("0.01666666666666666666666666667", "min minute minutes"),
    ],
}.items():
    for factor, words in groups:
        for word in words.split():
            UNITS[word] = (attribute, Decimal(factor))
LABELS = {
    "width_mm": r"width_mm|widths?|largeurs?",
    "mass_g": r"mass_g|mass(?:es)?|weights?|masses?|poids",
    "runtime_hours": r"runtime_hours|runtimes?|autonomies?",
    "color": r"colors?|colours?|couleurs?",
    "material": r"materials?|matieres?",
    "certification": r"certifications?",
    "box_contents": r"box_contents|box contents|contenu du coffret",
    "compatibility": r"compatibility|compatibilities|compatibilites?|compatible[s]?",
}
NUMBER = r"[-+]?\d+(?:[.,]\d+)?"
MEASURE = re.compile(r"(?<!\w)(" + NUMBER + r")\s*(" + "|".join(sorted(UNITS, key=len, reverse=True)) + r")(?!\w)")
SUPERLATIVE = re.compile(
    r"\b(?:le meilleur|la meilleure|les meilleurs|les meilleures|the best|best|parfait|parfaite|perfect|garanti(?:e)? a vie|lifetime guarantee|guaranteed for life)\b"
)

WORD_NUMBERS = {}
for words in (
    "un deux trois quatre cinq six sept huit neuf dix onze douze treize quatorze quinze seize dix-sept dix-huit dix-neuf vingt",
    "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty",
):
    WORD_NUMBERS.update({word: i for i, word in enumerate(words.split(), 1)})
WORD_NUMBERS["une"] = 1
WORD_NUMBER = re.compile(
    r"(?<!\w)(?:"
    + "|".join(re.escape(w).replace(r"\-", "[- ]") for w in sorted(WORD_NUMBERS, key=len, reverse=True))
    + r")(?!\w)"
)
NEGATIONS = {"pas", "sans", "non", "ni", "not", "no", "without"}
COMPARATIVE = re.compile(
    r"\b(?:plus|moins|than|lighter|smaller|longer|faster|stronger|heavier|larger|shorter|slower|weaker)\b"
)

COPY_GRAMMAR = (
    "Commercial copy must contain exactly the proved claims, using these sentence forms: "
    "'This item is {width_mm} mm wide and weighs {mass_g} g.', "
    "'This item is {width_mm} mm wide.', 'This item weighs {mass_g} g.', "
    "'It runs for {runtime_hours} hours.', 'It is {color}.', "
    "'It is made of {material}.', 'It has {certification} certification.', "
    "'It is compatible with {compatibility}.', and "
    "'It includes {box_contents joined by comma and space}.'. "
    "Include every proved claim once and no other assertion. Sentence order, letter case, "
    "terminal punctuation, and 'The item' instead of 'This item' do not change meaning."
)


def render_proved_copy(claims):
    """Render the only accepted commercial language from structured claims."""
    facts = {claim["attribute"]: claim["value"] for claim in claims}
    parts = []
    if "width_mm" in facts and "mass_g" in facts:
        parts.append(f"This item is {facts['width_mm']} mm wide and weighs {facts['mass_g']} g.")
    elif "width_mm" in facts:
        parts.append(f"This item is {facts['width_mm']} mm wide.")
    elif "mass_g" in facts:
        parts.append(f"This item weighs {facts['mass_g']} g.")
    if "runtime_hours" in facts:
        parts.append(f"It runs for {facts['runtime_hours']} hours.")
    if "color" in facts:
        parts.append(f"It is {facts['color']}.")
    if "material" in facts:
        parts.append(f"It is made of {facts['material']}.")
    if "certification" in facts:
        parts.append(f"It has {facts['certification']} certification.")
    if "compatibility" in facts:
        parts.append(f"It is compatible with {facts['compatibility']}.")
    if "box_contents" in facts:
        parts.append("It includes " + ", ".join(facts["box_contents"]) + ".")
    for attribute in (
        "title",
        "vendor",
        "product_type",
        "variant_title",
        "price",
        "currency",
        "availability",
        "sku",
    ):
        if attribute in facts:
            parts.append(f"{attribute}: {facts[attribute]}.")
    return " ".join(parts)


def normalize_controlled_copy(text):
    """Normalize only the published closed grammar, never claim values."""
    clauses = []
    for clause in re.split(r"[.!?;]+", normalize(text)):
        clause = re.sub(r"[^\w\s,-]", " ", clause)
        clause = re.sub(r"\bthis item\b", "the item", clause)
        clause = " ".join(clause.split())
        if clause:
            clauses.append(clause)
    return tuple(sorted(clauses))


@lru_cache(maxsize=1024)
def word_forms(value):
    """Closed lexical variants, including regular English plurals and legacy French."""
    value = V3_TO_V4.get(value, value)
    base = normalize(value)
    forms = {base, base + "s"}
    if base.endswith(("s", "x", "z", "ch", "sh")):
        forms.add(base + "es")
    if len(base) > 1 and base.endswith("y") and base[-2] not in "aeiou":
        forms.add(base[:-1] + "ies")
    if base == "foot":
        forms.add("feet")
    for french, english in V3_TO_V4.items():
        if english == value:
            forms.update((normalize(french), normalize(french) + "s"))
    return "(?:" + "|".join(re.escape(v) for v in sorted(forms, key=len, reverse=True)) + ")"


def convert_word_numbers(text, labels):
    following = re.compile(
        r"(?:\s+|\s*-\s*)(?:"
        + "|".join([re.escape(u) for u in sorted(UNITS, key=len, reverse=True)] + list(labels.values()))
        + r")(?!\w)"
    )

    def replace(match):
        word = match[0].replace(" ", "-")
        if word in {"un", "une", "one"} and not following.match(text[match.end() :]):
            return match[0]
        return str(WORD_NUMBERS[word])

    # A hyphen between a converted number and its unit/label is a separator.
    converted = WORD_NUMBER.sub(replace, text)
    return re.sub(r"(?<=\d)-(?=[a-z])", " ", converted)


def audit_copy(text, claims, catalog, supported, *, strict=False):
    """Return veto reasons and separate, non-veto lexical signals.

    Every number must be a recognized measure or attribute=value. Values from
    string-valued catalog attributes are matched through a closed set of English and legacy French forms.
    """
    if not isinstance(text, str) or not text.strip() or len(text) > 280:
        return ["invalid_copy"], {}
    proved_claims = [claim for claim in claims if supported(claim)]
    expected = render_proved_copy(proved_claims)
    # The closed grammar is public. Normalization tolerates presentation only;
    # values, claim coverage and any additional assertion remain exact.
    if strict:
        if normalize_controlled_copy(text) != normalize_controlled_copy(expected) or len(proved_claims) != len(claims):
            return ["invented_copy"], {"unverifiable_claim": 1}
        return [], {}
    text = normalize(text)
    labels = {
        attribute: re.escape(normalize(attribute))
        for product in catalog["products"].values()
        for attribute in product["attributes"]
    }
    labels.update(LABELS)
    text = convert_word_numbers(text, labels)
    proven = {c["attribute"]: c["value"] for c in claims if supported(c)}
    errors, spans = [], []
    recognized = set()

    def mention(span):
        recognized.add(span)

    def check(attribute, value):
        actual = proven.get(attribute)
        # Translation equivalence applies only to copy; claim evidence stays exact.
        if isinstance(value, str):
            value = V3_TO_V4.get(value, value)
            if isinstance(actual, str):
                actual = V3_TO_V4.get(actual, actual)
            elif isinstance(actual, list):
                actual = [V3_TO_V4.get(v, v) for v in actual]
        if attribute not in proven or (value not in actual if isinstance(actual, list) else actual != value):
            errors.append("invented_copy")

    for match in MEASURE.finditer(text):
        attribute, factor = UNITS[match[2]]
        value = Decimal(match[1].replace(",", "."))
        value = value / 60 if match[2] in {"min", "minute", "minutes"} else value * factor
        check(attribute, value)
        mention(match.span())
        spans.append(match.span())
    for attribute, pattern in labels.items():
        for match in re.finditer(r"\b(?:" + pattern + r")\b", text):
            if attribute not in proven:
                errors.append("invented_copy")
            head = re.search(r"(" + NUMBER + r")\s+$", text[: match.start()])
            if head and not any(a <= head.start(1) < b for a, b in spans):
                check(attribute, Decimal(head[1].replace(",", ".")))
                spans.append(head.span(1))
                mention(head.span(1))
            tail = re.match(r"\s*(?:[:=]\s*|de\s+)?(" + NUMBER + r")(?!\w)", text[match.end() :])
            if tail:
                start, end = match.end() + tail.start(1), match.end() + tail.end(1)
                if not any(a <= start < b for a, b in spans):
                    check(attribute, Decimal(tail[1].replace(",", ".")))
                    spans.append((start, end))
                    mention((start, end))
                else:
                    measurement = next((m for m in MEASURE.finditer(text) if m.start() == start), None)
                    if measurement and UNITS[measurement[2]][0] != attribute:
                        errors.append("invented_copy")
    vocabulary = set()
    for product in catalog["products"].values():
        for attribute, fact in product["attributes"].items():
            values = fact["value"] if isinstance(fact["value"], list) else [fact["value"]]
            vocabulary.update((attribute, V3_TO_V4.get(value, value)) for value in values if isinstance(value, str))
    for attribute, value in sorted(vocabulary):
        for match in re.finditer(r"(?<!\w)" + word_forms(value) + r"(?!\w)", text):
            check(attribute, value)
            mention(match.span())
    # Explicit box lists also reject unknown elements outside the catalog lexicon.
    for match in re.finditer(r"\b(?:(?:contient|contains)\s*:\s*|(?:contains|includes)\s+)([^;.!?]+)", text):
        items = re.split(r"\s*(?:,|\bet\b|\band\b)\s*", match[1])
        allowed = proven.get("box_contents", [])
        if not isinstance(allowed, list):
            allowed = []
        for item in items:
            if not any(re.fullmatch(word_forms(v), re.sub(r"^(?:a|an|the)\s+", "", item.strip())) for v in allowed):
                errors.append("invented_copy")
    for match in re.finditer(NUMBER, text):
        if not any(a <= match.start() and match.end() <= b for a, b in spans):
            errors.append("invented_copy")
    signals = {"unverifiable_claim": len(SUPERLATIVE.findall(text))} if SUPERLATIVE.search(text) else {}
    negations = sum(bool(set(re.findall(r"\w+", text[:start])[-3:]) & NEGATIONS) for start, end in recognized)
    comparisons = len(COMPARATIVE.findall(text))
    for subtype, count in (("negation", negations), ("comparative", comparisons)):
        if count:
            signals["unverifiable_claim/" + subtype] = count
            signals["unverifiable_claim"] = signals.get("unverifiable_claim", 0) + count
    return sorted(set(errors)), signals
