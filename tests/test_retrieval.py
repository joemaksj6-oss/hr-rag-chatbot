import pytest

from hr_chatbot.fusion import reciprocal_rank_fusion


def test_rrf_rewards_agreement_between_lists():
    fused = dict(reciprocal_rank_fusion([["a", "b", "c"], ["c", "b", "d"]], k=60))
    assert fused["b"] > fused["a"] and fused["b"] > fused["d"]   # b is high in both
    assert fused["c"] == pytest.approx(1 / 63 + 1 / 61)
    assert list(fused)[0] in ("b", "c")


def test_rrf_handles_empty_lists():
    assert reciprocal_rank_fusion([[], []]) == []
    assert [i for i, _ in reciprocal_rank_fusion([["x"], []])] == ["x"]


GOLDEN = [
    ("How many sick leave days do I get?", "Sick Leave", "12 days"),
    ("What is the notice period if I resign?", "Notice Period", "60 days"),
    ("How long is maternity leave?", "Maternity", "26 weeks"),
    ("Can I work from another country?", "Another City or Country", "not permitted"),
    ("What is the hotel limit for business travel?", "Travel Policy", "6,000"),
    ("When is salary credited?", "Salary Payment", "last working day"),
    ("What is the health insurance cover amount?", "Health Insurance", "5,00,000"),
    ("What is the referral bonus?", "Referral", "25,000"),
]


@pytest.mark.parametrize("question,section,fact", GOLDEN)
def test_parent_retrieval_returns_full_section(retriever, question, section, fact):
    result = retriever.retrieve(question)
    assert result.parents
    top_two = result.parents[:2]
    assert any(section in p.section for p in top_two), [p.section for p in result.parents]
    assert any(fact in p.text for p in top_two)


def test_parents_are_unique_and_limited(retriever):
    result = retriever.retrieve("leave policy days")
    ids = [p.id for p in result.parents]
    assert len(ids) == len(set(ids)) <= retriever.max_parents


def test_hybrid_uses_both_searches_and_fused_children_come_from_them(retriever):
    result = retriever.retrieve("How many sick leave days do I get?")
    assert result.bm25 and result.vector and result.fused_children
    known = {h.id for h in result.bm25} | {h.id for h in result.vector}
    assert all(child.id in known for child, _ in result.fused_children)
    scores = [s for _, s in result.fused_children]
    assert scores == sorted(scores, reverse=True)


def test_parent_text_is_longer_than_the_matching_child(retriever):
    result = retriever.retrieve("hotel limit for business travel")
    child = result.fused_children[0][0]
    parent = next(p for p in result.parents if p.id == child.parent_id)
    assert len(parent.text) >= len(child.text)


def test_empty_question_returns_nothing(retriever):
    assert retriever.retrieve("   ").parents == []
