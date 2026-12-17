import json

import pytest
from pydantic import ValidationError

from evaluation.evaluate import AnswerEval
from evaluation.test_cases import load_test_cases


@pytest.mark.parametrize("field", ["accuracy", "completeness", "relevance"])
@pytest.mark.parametrize("value", [0, 0.5, 5.5, 10])
def test_answer_eval_rejects_scores_outside_documented_scale(field, value):
    scores = {"accuracy": 3, "completeness": 3, "relevance": 3, "feedback": "ok"}
    scores[field] = value
    with pytest.raises(ValidationError):
        AnswerEval(**scores)


def test_answer_eval_accepts_scale_boundaries():
    result = AnswerEval(accuracy=1, completeness=5, relevance=3.5, feedback="ok")
    assert result.accuracy == 1
    assert result.completeness == 5


def test_load_test_cases_skips_blank_lines(tmp_path):
    path = tmp_path / "cases.jsonl"
    rows = [
        {"question": "first", "expected_answer": "one", "expected_keywords": ["one"], "category": "general"},
        {"question": "second", "expected_answer": "two", "expected_keywords": ["two"], "category": "general"},
    ]
    path.write_text(json.dumps(rows[0]) + "\n\n  \n" + json.dumps(rows[1]) + "\n", encoding="utf-8")
    cases = load_test_cases(path)
    assert [case.question for case in cases] == ["first", "second"]
