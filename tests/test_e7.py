"""E7 테스트 (docs/E7_DESIGN.md 10.3). 지금은 Δ_p 나누기(7.7)만. 언어 모델은 가짜로 대신한다."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from e7 import NEUTRAL, delta_p, dp_contexts, split_e5


def span(text, w):
    s = text.index(w)
    return s, s + len(w)


def test_riddle_split_uses_answer_as_frame():
    t = "What kind of dog did the baker adopt? A bagel."
    sp = split_e5(t, *span(t, "bagel"), "riddle")
    assert sp.prev == "What kind of dog did the baker adopt?"
    assert sp.front == "A" and sp.cont == " bagel" and not sp.attached
    assert dp_contexts(sp) == ("What kind of dog did the baker adopt? A", f"{NEUTRAL} A")


def test_riddle_answer_starting_with_wp():
    t = "What does the heavenly dictionary do? Divine words."
    sp = split_e5(t, *span(t, "Divine"), "riddle")
    assert sp.front == "" and sp.cont == " Divine"
    assert dp_contexts(sp) == ("What does the heavenly dictionary do?", NEUTRAL)


def test_oneliner_split_two_words_before():
    t = "After a long day at the bakery, all he wanted was to crawl into bread."
    sp = split_e5(t, *span(t, "bread"), "oneliner")
    assert sp.front == "crawl into" and sp.cont == " bread"
    assert sp.prev == "After a long day at the bakery, all he wanted was to"


def test_attached_quote_stays_in_front():
    t = "I told my dog a joke. It really hit the 'bone'."
    sp = split_e5(t, *span(t, "bone"), "oneliner")
    assert sp.attached and sp.cont == "bone" and sp.front.endswith("'")
    assert sp.front == "hit the '"


def test_only_wp_tokens_are_scored_and_empty_prev_is_undefined():
    calls = []

    class Fake:
        def continuation(self, prefix, conts):
            calls.append((prefix, tuple(conts)))
            return [(-1.0 if prefix.startswith(NEUTRAL) else -0.25, 1)], None

    t = "What kind of dog did the baker adopt? A bagel."
    r = delta_p(Fake(), split_e5(t, *span(t, "bagel"), "riddle"))
    assert abs(r["dp"] - 0.75) < 1e-9
    assert all(c == (" bagel",) for _, c in calls)  # 구절 앞쪽(A)은 조건에만, 뒤 마침표는 재지 않음
    t2 = "Bread is good."
    assert delta_p(Fake(), split_e5(t2, *span(t2, "Bread"), "oneliner"))["dp"] is None
