import json

from app.llm import LLMError
from app.rag import NOT_FOUND
from app.schemas import LLMAnswer


def test_answer_includes_cited_source(rag):
    response = rag.ask("How do plants make food?", top_k=2)
    assert response.answered
    assert [s.id for s in response.sources] == [0]


def test_invented_citation_is_rejected(rag, llm):
    llm.replies[LLMAnswer] = LLMAnswer(answered=True, answer="Made up.", cited_ids=[999])
    response = rag.ask("How do plants make food?", top_k=2)
    assert not response.answered
    assert response.answer == NOT_FOUND


def test_question_and_passages_are_sent_as_json(rag, llm):
    rag.ask('Quote" } test', top_k=1)
    payload = json.loads(llm.prompts[0])
    assert payload["question"] == 'Quote" } test'
    assert len(payload["passages"]) == 1


def test_rerank_changes_the_order(rag):
    rag.rerank = True
    assert [h.id for h in rag.retrieve("plants", 3)] == [2, 1, 0]


def test_failed_rerank_keeps_search_order(rag, llm):
    before = [h.id for h in rag.retrieve("plants", 3)]
    rag.rerank, llm.error = True, LLMError("down")
    assert [h.id for h in rag.retrieve("plants", 3)] == before
