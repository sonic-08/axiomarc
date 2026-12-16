"""Bilingual (English/Hindi) translations for categories, statuses, and explanations."""

from backend.schemas.common import Language

CATEGORY_LABELS: dict[str, dict[Language, str]] = {
    "SIGN_ERROR": {"en": "Sign Error", "hi": "चिह्न त्रुटि"},
    "ALGEBRAIC_TRANSFORMATION": {
        "en": "Algebraic Transformation Error",
        "hi": "बीजगणितीय रूपांतरण त्रुटि",
    },
    "OPERATION_ERROR": {"en": "Operation Error", "hi": "संक्रिया त्रुटि"},
    "FACTORING_ERROR": {"en": "Factoring Error", "hi": "गुणनखंड त्रुटि"},
    "EQUIVALENCE_ERROR": {"en": "Equivalence Error", "hi": "समतुल्यता त्रुटि"},
    "ARITHMETIC_ERROR": {"en": "Arithmetic Error", "hi": "अंकगणितीय त्रुटि"},
    "UNSUPPORTED_STEP": {"en": "Unsupported Step", "hi": "असमर्थित चरण"},
    "UNIT_CONVERSION": {"en": "Unit Conversion Error", "hi": "इकाई रूपांतरण त्रुटि"},
}

STATUS_LABELS: dict[str, dict[Language, str]] = {
    "correct": {"en": "Correct", "hi": "सही"},
    "incorrect": {"en": "Incorrect", "hi": "गलत"},
    "unverified": {"en": "Unverified", "hi": "असत्यापित"},
}

VERIFICATION_LABELS: dict[str, dict[Language, str]] = {
    "symbolic": {"en": "Symbolic (SymPy)", "hi": "प्रतीकात्मक (SymPy)"},
    "unverified": {"en": "Unverified", "hi": "असत्यापित"},
}

EXPLANATION_TEMPLATES: dict[str, dict[Language, str]] = {
    "SIGN_ERROR": {
        "en": "A term's sign was not reversed correctly when rearranging or transforming the equation.",
        "hi": "समीकरण को व्यवस्थित या रूपांतरित करते समय किसी पद का चिह्न सही ढंग से नहीं बदला गया।",
    },
    "SIGN_MOVE_ADD": {
        "en": "Removing a positive term requires subtracting it from both sides, not adding it.",
        "hi": "धनात्मक पद हटाने के लिए दोनों पक्षों से उसे घटाना होगा, जोड़ना नहीं।",
    },
    "SIGN_MOVE_SUB": {
        "en": "Removing a negative term requires adding it to both sides, not subtracting it.",
        "hi": "ऋणात्मक पद हटाने के लिए दोनों पक्षों में उसे जोड़ना होगा, घटाना नहीं।",
    },
    "OPERATION_ERROR": {
        "en": "The inverse operation applied to both sides does not match the coefficient or operation.",
        "hi": "दोनों पक्षों पर लगाई गई विपरीत संक्रिया गुणांक या संक्रिया से मेल नहीं खाती।",
    },
    "FACTORING_ERROR": {
        "en": "Expanding the factored expression does not match the previous quadratic.",
        "hi": "गुणनखंडित व्यंजक का विस्तार पिछले द्विघात समीकरण से मेल नहीं खाता।",
    },
    "EQUIVALENCE_ERROR": {
        "en": "This transformation does not preserve all solutions of the previous step.",
        "hi": "यह रूपांतरण पिछले चरण के सभी हलों को सुरक्षित नहीं रखता।",
    },
    "ARITHMETIC_ERROR": {
        "en": "The arithmetic calculation in this step does not match the previous line.",
        "hi": "इस चरण की अंकगणितीय गणना पिछली पंक्ति से मेल नहीं खाती।",
    },
    "UNSUPPORTED_STEP": {
        "en": "This step uses notation outside the supported intermediate algebra parser and cannot be verified.",
        "hi": "यह चरण समर्थित मध्यवर्ती बीजगणित पार्सर के दायरे से बाहर है और सत्यापित नहीं किया जा सकता।",
    },
    "ALGEBRAIC_TRANSFORMATION": {
        "en": "This algebraic transformation is not equivalent to the previous line.",
        "hi": "यह बीजगणितीय रूपांतरण पिछली पंक्ति के समतुल्य नहीं है।",
    },
    "UNIT_CONVERSION": {
        "en": "The unit conversion in this step is inconsistent with the previous quantity.",
        "hi": "इस चरण में इकाई रूपांतरण पिछली मात्रा के अनुरूप नहीं है।",
    },
}


def translate_category(category: str | None, language: Language) -> str | None:
    """Return localized display label for a misconception category."""
    if category is None:
        return None
    entry = CATEGORY_LABELS.get(category)
    return entry[language] if entry else category


def translate_status(status_val: str, language: Language) -> str:
    """Return localized display label for verification status."""
    entry = STATUS_LABELS.get(status_val)
    return entry[language] if entry else status_val


def translate_verification(verification_val: str, language: Language) -> str:
    """Return localized display label for verification method."""
    entry = VERIFICATION_LABELS.get(verification_val)
    return entry[language] if entry else verification_val


def translate_explanation(
    category_or_key: str,
    language: Language,
    *,
    fallback: str | None = None,
) -> str:
    """Return localized mathematical explanation without leaking the final answer."""
    entry = EXPLANATION_TEMPLATES.get(category_or_key)
    if entry:
        return entry[language]
    return fallback or ""
