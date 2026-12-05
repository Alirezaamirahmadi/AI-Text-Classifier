"""Small checks for Stage 13's selectable prompt drafts."""
from unittest.mock import Mock, patch

import pytest

from src.rag.citation_validation import split_claims, validate_citations
from src.rag.generation import PROMPT_VARIANTS, generate_answer


@pytest.mark.parametrize("version", ["A", "B", "C", "D"])
def test_prompt_variant_uses_question_context_and_citation_rules(monkeypatch, version):
    monkeypatch.setenv("LLM_BASE_URL", "http://model.test/v1/chat/completions")
    monkeypatch.setenv("RAG_PROMPT_VERSION", version)
    response = Mock()
    response.json.return_value = {
        "choices": [{"message": {"content": "A grounded answer [Source 1]."}}],
        "usage": {"total_tokens": 9},
    }
    response.raise_for_status.return_value = None

    with patch("src.rag.generation.httpx.post", return_value=response) as post:
        answer = generate_answer("What is asked?", "[Source 1] Evidence text.")

    messages = post.call_args.kwargs["json"]["messages"]
    prompt_text = "\n".join(message["content"] for message in messages)
    assert answer == "A grounded answer [Source 1]."
    assert "What is asked?" in prompt_text
    assert "Evidence text." in prompt_text
    assert version in PROMPT_VARIANTS
    assert "Source" in prompt_text


def test_bullet_claims_are_checked_separately():
    answer = "- First factual claim [Source 1].\n- Second factual claim without a citation."
    chunks = [{"text": "First factual claim is supported here."}]

    result = validate_citations(answer, chunks)

    assert len(result["claim_results"]) == 2
    assert result["claim_results"][0]["citations"] == [1]
    assert result["claim_results"][1]["status"] == "uncited"
    assert result["uncited_claims"] == 1
