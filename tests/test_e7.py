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


# ---------------------------------------------------------------- v4 (10.3)
import e7


def test_f1_parse_filters():
    raw = 'Sure! ["crawl into bed", "go to bed", "a bed and a bed", "made the beds", ' \
          '"one two three four five six bed", "bread and bed", "go to bed"] thanks'
    good, bad = e7.parse_frames(raw, "bed", "bread")
    assert good == ["crawl into bed", "go to bed"]
    why = {b["frame"]: b["reasons"] for b in bad}
    assert "wa_count" in why["a bed and a bed"]
    assert "wa_count" in why["made the beds"] or "wa_other_form" in why["made the beds"]
    assert "length" in why["one two three four five six bed"]
    assert "wp_present" in why["bread and bed"]
    assert "duplicate" in why["go to bed"]


def test_f2_swap_case_and_article():
    assert e7.swap_frame("crawl into bed", "bed", "bread")[0] == "crawl into bread"
    assert e7.swap_frame("Bed and breakfast", "bed", "bread")[0] == "Bread and breakfast"
    assert e7.swap_frame("wait for an hour", "hour", "tower")[0] == "wait for a tower"
    fp, s, e = e7.swap_frame("crawl into bed", "bed", "bread")
    assert fp[s:e] == "bread" and e7.front_of(fp, s) == "crawl into"


def test_f3_scene_checks():
    ok = dict(ok_parse=True, possible=True, situation="A tiny ant has walked across the kitchen all day and finds a soft loaf.")
    assert e7.scene_reasons(ok, "crawl into bread", "bread", "bed") == []
    assert "scene_names_word" in e7.scene_reasons(dict(ok, situation="An ant finds some bread."), "crawl into bread", "bread", "bed")
    assert "scene_names_word" in e7.scene_reasons(dict(ok, situation="An ant goes to its beds."), "crawl into bread", "bread", "bed")
    # 두 단어("crawl into")만 겹치면 통과, 세 단어가 겹치면 실패
    assert e7.scene_reasons(dict(ok, situation="The ant wants to crawl into the loaf."), "crawl into bread", "bread", "bed") == []
    assert "scene_copies_frame" in e7.scene_reasons(dict(ok, situation="Ants crawl into bread crumbs."), "crawl into bread", "bread", "bed")
    assert "not_possible" in e7.scene_reasons(dict(ok, possible=False), "crawl into bread", "bread", "bed")
    assert e7.parse_scene("no json here")["ok_parse"] is False


def test_f5_checks():
    fr = "crawl into bread"
    ok = e7.assemble("After marching across the counter all day, the tired ant was ready to crawl into bread", "oneliner", fr)
    assert ok["added_period"] and e7.f5_reasons(ok, "oneliner", fr, "bread", "bed", "food made from dough", "furniture", set()) == []
    bad = e7.assemble("The ant was ready to crawl into the bread.", "oneliner", fr)
    assert "ending" in e7.f5_reasons(bad, "oneliner", fr, "bread", "bed", "", "", set())
    meta = e7.assemble("This joke is about an ant ready to crawl into bread.", "oneliner", fr)
    assert "meta" in e7.f5_reasons(meta, "oneliner", fr, "bread", "bed", "", "", set())
    wa = e7.assemble("Too tired for bed, the ant chose to crawl into bread.", "oneliner", fr)
    assert "wa_present" in e7.f5_reasons(wa, "oneliner", fr, "bread", "bed", "", "", set())
    rid = e7.assemble("What does a tired ant do at night?", "riddle", fr)
    assert rid["text"] == "What does a tired ant do at night? Crawl into bread."
    assert e7.f5_reasons(rid, "riddle", fr, "bread", "bed", "", "", set()) == []
    two_q = e7.assemble("Why? What does a tired ant do at night?", "riddle", fr)
    assert "shape" in e7.f5_reasons(two_q, "riddle", fr, "bread", "bed", "", "", set())
    from e5v2 import norm_dup
    assert "duplicate" in e7.f5_reasons(rid, "riddle", fr, "bread", "bed", "", "", {norm_dup(rid["text"])})


def test_prompts_never_carry_the_other_word():
    """11절 1 (MUST NOT): F3·F4에는 w_a·g_a·frame_a가, F1에는 w_p·g_p가 들어갈 자리가 없다."""
    for n in ("f3_situation", "f4_riddle", "f4_oneliner"):
        t = (e7.PROMPTS / f"{n}.txt").read_text(encoding="utf-8")
        assert "{w_a}" not in t and "{g_a}" not in t and "{frame_a}" not in t
    t = (e7.PROMPTS / "f1_frames.txt").read_text(encoding="utf-8")
    assert "{w_p}" not in t and "{g_p}" not in t
    p = e7.f4_prompt("oneliner", "crawl into bread", "A tiny ant finds a soft loaf.", "bread", "food made from dough")
    assert not e7.leaks(p, "bed", "a piece of furniture for sleeping", "crawl into bed")
    p = e7.prompt("f3_situation", frame_p="crawl into bread", w_p="bread", g_p="food made from dough")
    assert not e7.leaks(p, "bed", "crawl into bed")
    assert e7.leaks("go to bed now", "bed")


def test_affix_rule():
    assert e7.affix_derived("lay", "layer") == "-er"
    assert e7.affix_derived("create", "creator") == "-or"
    assert e7.affix_derived("liar", "liner") is None
    assert e7.affix_derived("do", "redo") == "re-"


def test_v4_dp_split_uses_text_before_frame():
    t = "What does a tired ant do at night? Crawl into bread."
    s = t.index("bread")
    sp = e7.split_v4(t, s, s + 5, "crawl into bread", len("crawl into "))
    assert sp.prev == "What does a tired ant do at night?" and sp.front == "Crawl into" and sp.cont == " bread"
    t2 = "After a long day the tired ant was ready to crawl into bread."
    s2 = t2.index("bread")
    sp2 = e7.split_v4(t2, s2, s2 + 5, "crawl into bread", len("crawl into "))
    assert sp2.prev == "After a long day the tired ant was ready to" and sp2.front == "crawl into"


def test_f1_parse_accepts_wrapped_object():
    """OLMo-2 32B는 {"phrases": [...]}로 감싸 낸다 (파일럿 A, 2026-12-08)."""
    raw = '{"phrases": ["in debt", "pay off debt", "debt relief", "credit card debt"]}'
    good, bad = e7.parse_frames(raw, "debt", "bet")
    assert good == ["in debt", "pay off debt", "debt relief", "credit card debt"] and bad == []
    assert e7.parse_scene('{"answer": {"possible": true, "situation": "A man returns all the money he lost."}}')["possible"] is True
