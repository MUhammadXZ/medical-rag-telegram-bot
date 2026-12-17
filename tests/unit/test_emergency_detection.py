from __future__ import annotations

from app.data.emergency_detection import (
    EMERGENCY_RESPONSE_TEMPLATE,
    is_emergency_query,
    maybe_get_emergency_response,
)


def test_detects_single_red_flags() -> None:
    assert is_emergency_query("Patient has breathing difficulty since morning") is True
    assert is_emergency_query("New facial swelling after medication") is True
    assert is_emergency_query("There was a loss of consciousness") is True


def test_detects_repeated_vomiting_with_lethargy_only_when_both_present() -> None:
    assert is_emergency_query("Child has repeated vomiting and lethargy") is True
    assert is_emergency_query("Child has repeated vomiting") is False
    assert is_emergency_query("Child is lethargic") is False


def test_returns_emergency_template_when_detected() -> None:
    response = maybe_get_emergency_response("My father is unconscious right now")
    assert response == EMERGENCY_RESPONSE_TEMPLATE


def test_returns_none_when_no_red_flag() -> None:
    assert maybe_get_emergency_response("Mild headache after poor sleep") is None


import pytest


@pytest.mark.parametrize(
    "message",
    [
        "My baby has swollen lips and is struggling to breathe after milk",
        "his face is swelling up after the formula",
        "she can't breathe properly",
        "the baby is wheezing and turning blue",
        "he passed out after drinking milk",
        "I think this is anaphylaxis",
        "رضيعي شفايفه متورمة وبيتنفس بصعوبة بعد الحليب",
        "تورم في وجه الطفل بعد شرب الحليب",
        "الطفل يعاني من صعوبة في التنفس",
        "الطفل مش قادر يتنفس",
        "فقدان الوعي بعد تناول الحليب",
        "أغمي عليه فجأة",
        "ازرقاق الشفاه عند الرضيع",
        "الطفل بيستفرغ كتير وعنده خمول",
    ],
)
def test_detects_realistic_english_and_arabic_red_flags(message: str) -> None:
    assert is_emergency_query(message) is True


@pytest.mark.parametrize(
    "message",
    [
        "Is lactose-free milk safe for a child with CMPA?",
        "What is the difference between CMPA and lactose intolerance?",
        "My baby has mild eczema and some gas after feeding",
        "The child vomited once after milk",
        "ما الفرق بين حساسية بروتين الحليب وعدم تحمل اللاكتوز؟",
        "ما هي بدائل الحليب المناسبة للرضع؟",
        "الطفل عنده طفح جلدي خفيف",
        "I bought a blue shirt",
    ],
)
def test_does_not_flag_ordinary_questions(message: str) -> None:
    assert is_emergency_query(message) is False
