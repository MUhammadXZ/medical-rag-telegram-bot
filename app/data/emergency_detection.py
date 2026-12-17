from __future__ import annotations

import re

EMERGENCY_RESPONSE_TEMPLATE = (
    "🚨 This may be a medical emergency.\n"
    "Seek immediate in-person care now: call your local emergency number or go to the nearest emergency department.\n"
    "If the person is unconscious, has severe breathing trouble, or symptoms are rapidly worsening, call emergency services immediately.\n\n"
    "🚨 قد تكون هذه حالة طارئة.\n"
    "اطلب رعاية طبية عاجلة الآن: اتصل بالإسعاف أو توجّه إلى أقرب قسم طوارئ.\n"
    "إذا كان الشخص فاقدًا للوعي أو يعاني من صعوبة شديدة في التنفس أو تتفاقم الأعراض بسرعة، فاتصل بالإسعاف فورًا."
)

_ARABIC_DIACRITICS = re.compile(r"[\u064B-\u0652\u0640]")
_ARABIC_LETTER_MAP = str.maketrans(
    {"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي"}
)


def _normalize(text: str) -> str:
    """Lowercase, collapse whitespace and fold common Arabic spelling variants."""
    text = _ARABIC_DIACRITICS.sub("", text.lower()).translate(_ARABIC_LETTER_MAP)
    return re.sub(r"\s+", " ", text.strip())


def _compile(*patterns: str) -> re.Pattern[str]:
    return re.compile("|".join(f"(?:{pattern})" for pattern in patterns))


# Up to three words between a symptom word and a body part ("swollen upper lip").
_GAP = r"(?:\S+\s+){0,3}"

_EN_BODY_PARTS = r"(?:lips?|face|facial|tongue|throat|eyelids?|mouth)"
_EN_SWELLING = r"(?:swollen|swelling|swelled|swells?)"
_AR_BODY_PARTS = r"(?:ال)?(?:شف(?:اه|ايف|ت)\S*|وجه\S*|لسان\S*|حلق\S*|جفون\S*|فم\S*)"
_AR_SWELLING = r"(?:تورم\S*|متورم\S*|ورم\S*|وارم\S*|انتفاخ\S*|منتفخ\S*|انتفخ\S*|بيتورم\S*)"

# Red flags that are dangerous enough to warn on their own. A false alarm costs a doctor visit;
# a missed red flag can cost a life, so these patterns deliberately favour recall.
_SINGLE_RED_FLAGS = _compile(
    # Breathing difficulty (English)
    r"\b(?:breathing (?:difficulty|problems?|trouble)|difficulty breathing|trouble breathing"
    r"|struggl\w* to breathe|hard to breathe|(?:can'?t|cannot|unable to) breathe|not breathing"
    r"|stopped breathing|gasping|wheez\w+|short(?:ness)? of breath|labou?red breathing|noisy breathing)\b",
    # Breathing difficulty (Arabic)
    r"صعوب\S* (?:في )?(?:ال)?(?:تنفس|نفس)",
    r"ضيق (?:في )?(?:ال)?(?:تنفس|نفس)",
    r"(?:يتنفس|بيتنفس|تتنفس|بتتنفس) (?:ب)?صعوب\S*",
    r"(?:مش|لا|ما) (?:بيقدر|يقدر|قادر|عارف|يستطيع|بيعرف) (?:ي|ال)?تنفس",
    r"(?:توقف|وقف|انقطع|انقطاع) (?:ال)?(?:تنفس|نفس)",
    r"(?:يختنق|بيختنق|اختناق|نهجان|لهث|ازيز|صفير (?:في )?(?:ال)?صدر)",
    # Face / lip / tongue / throat swelling
    rf"\b{_EN_SWELLING}\b\W+{_GAP}{_EN_BODY_PARTS}\b",
    rf"\b{_EN_BODY_PARTS}\b\W+{_GAP}\b{_EN_SWELLING}\b",
    rf"{_AR_SWELLING} {_GAP}{_AR_BODY_PARTS}",
    rf"{_AR_BODY_PARTS} {_GAP}{_AR_SWELLING}",
    # Loss of consciousness
    r"\b(?:loss of consciousness|lost consciousness|unconscious|unresponsive|passed out|fainted"
    r"|not waking|won'?t wake|floppy)\b",
    r"(?:فقدان (?:ال)?وعي|فاقد (?:ال)?وعي|فقد (?:ال)?وعي|اغماء|اغمي عليه|مغمي عليه|غيبوبه"
    r"|مش (?:بيرد|بيستجيب|بيفوق)|لا (?:يستجيب|يفيق))",
    # Anaphylaxis and blue colouring
    r"\banaphyla\w*",
    r"(?:\bتاق\b|صدمه تحسسيه)",
    r"\b(?:blue|bluish) (?:lips?|skin|face)\b|\bturning blue\b",
    rf"(?:ازرقاق|زرقه|ازرقت|ازرق) {_GAP}(?:ال)?(?:شف\S*|وجه\S*|جلد\S*)",
)

_REPEATED_VOMITING = _compile(
    r"\b(?:repeated vomiting|vomiting repeatedly|keeps? vomiting|persistent vomiting|projectile vomiting)\b",
    r"(?:قيء|تقيؤ|استفراغ|يستفرغ|بيستفرغ|رجع) (?:\S+ ){0,2}(?:متكرر|مرارا|كتير|كل شويه|باستمرار|مستمر)",
)
_LETHARGY = _compile(
    r"\b(?:lethargy|lethargic|very sleepy|drowsy)\b",
    r"(?:خمول|خامل|نعسان جدا|هامد|ذبول)",
)


def is_emergency_query(message: str) -> bool:
    """Return True when the message contains predefined emergency red flags (English or Arabic)."""
    normalized = _normalize(message)
    if _SINGLE_RED_FLAGS.search(normalized):
        return True
    return bool(_REPEATED_VOMITING.search(normalized) and _LETHARGY.search(normalized))


def maybe_get_emergency_response(message: str) -> str | None:
    """Return emergency template if a red flag is detected, otherwise None."""
    if is_emergency_query(message):
        return EMERGENCY_RESPONSE_TEMPLATE
    return None
