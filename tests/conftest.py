from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from src.kb_loader import load_knowledge_base
from src.utils.helpers import PROJECT_ROOT, read_json


@pytest.fixture()
def kb_records() -> list[dict]:
    return deepcopy(load_knowledge_base(PROJECT_ROOT / "data" / "knowledge_base.json"))


@pytest.fixture()
def demo_policy() -> dict:
    return deepcopy(read_json(PROJECT_ROOT / "data" / "demo_policy.json"))


@pytest.fixture()
def new_faq() -> dict:
    return {
        "id": "ADM011",
        "category": "Admissions",
        "question": "How can a transfer applicant request a demo credit review?",
        "answer": "A transfer applicant may request a fictional credit review through the admissions office after receiving an application receipt.",
        "alternate_questions": [
            "What is the transfer-student credit review process?",
            "Can previous coursework be reviewed during admission?",
        ],
        "keywords": ["transfer applicant", "credit review", "previous coursework", "admission review"],
        "source": "CampusIQ Demo Handbook - Admissions",
        "updated_at": "2026-12-01",
    }
