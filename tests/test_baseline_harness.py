"""Fast CPU checks of the baseline harnesses' model-free parts (no model download)."""
import numpy as np

from onlineslotdam import f4c, f4d


def test_bm25_ranks_the_matching_sentence_first():
    docs = ["Mara Velt lives in the city of Tokyo.", "The dog ran to the park.", "Velt likes tea."]
    ix = f4c.BM25(docs, b=0.75)
    s = ix.scores("Where does Mara Velt live?")
    assert int(np.argmax(s)) == 0
    assert f4c.topk_from_scores(s, 3, positive_only=True)[0] == 0
    assert f4c.topk_from_scores(np.zeros(3), 3, positive_only=True) == []


def test_arrange_orders():
    s = np.array([0.1, 0.9, 0.5])
    assert f4c.arrange([1, 2, 0], s, "chron") == [0, 1, 2]
    assert f4c.arrange([1, 2, 0], s, "best_last") == [0, 2, 1]


def test_chunks_split_on_sentences():
    assert f4c.chunks_of("One two. Three four! Five?", "sent") == ["One two.", "Three four!", "Five?"]
    assert f4c.chunks_of("One two. Three four.", "whole") == ["One two. Three four."]


def test_generated_text_exact_match():
    assert f4d.em(" Tokyo, where she", " Tokyo")
    assert f4d.em("Bra-zoun is his name", " Bra zoun")
    assert not f4d.em(" Tokyoite", " Tokyo")
    assert not f4d.em(" the city of Tokyo", " Tokyo")


def test_hard_templates_share_no_content_word():
    assert all(not v for v in f4d.check_hard_templates().values())


def test_holm_and_verdict():
    assert f4d.holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    assert f4d.verdict(-6.5, 1.0, 0.9, 0.5) == "LOSS"
    assert f4d.verdict(6.0, 0.0, 0.01, 0.5) == "WIN"
    assert f4d.verdict(1.0, -1.5, 0.4, 0.6) == "NULL"
    assert f4d.verdict(3.0, 0.0, 0.2, 0.5) == "INCONCLUSIVE"
