import json
from pathlib import Path
from pydantic import BaseModel, Field

TEST_CASES_PATH = str(Path(__file__).parent / "test_cases.jsonl")


class TestCase(BaseModel):
    question: str = Field(description="The question to ask the RAG system")
    keywords: list[str] = Field(description="Keywords that must appear in retrieved context")
    reference_answer: str = Field(description="The reference answer for this question")
    category: str = Field(description="Question category (e.g., direct_fact, spanning, temporal)")


def load_test_cases(path=TEST_CASES_PATH) -> list[TestCase]:
    test_cases = []
    with open(path, "r", encoding="utf-8") as file_handle:
        for line in file_handle:
            test_case_data = json.loads(line.strip()) if line.strip() else None
            test_cases.append(TestCase(**test_case_data)) if test_case_data else None
    return test_cases
