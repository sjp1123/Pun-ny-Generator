"""E13 생성 모델 선택 확인: 쌍 표본, 새 단계, 분석 (docs/E13_DESIGN.md)."""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from e13_report import analyse, cell_table, diff, run  # noqa: E402
from e5v2 import (PICK_ONLY_STAGES, POS_CHECK_STAGES, S4_STAGES, SAMPLES_E13, SAMPLES_V4, cells_v2, prompt_s1, prompt_s3,  # noqa: E402
                  s2_swap, samples_file)

MAIN = ROOT / "results" / "e5" / "main" / "olmo-2-0325-32b-instruct-4bit"
PAIRS = json.loads(SAMPLES_E13.read_text(encoding="utf-8"))["confirm"]


# ---------- 쌍 ----------

def test_pairs_are_new_and_disjoint():
    assert len(PAIRS) == 120 and Counter(p["stratum"] for p in PAIRS) == {"sub": 60, "indel": 60}
    w = [p[k].lower() for p in PAIRS for k in ("w_p", "w_a")]
    assert len(set(w)) == 240  # 120쌍 안에서도 단어가 겹치지 않는다
    used = set()
    for f in [*(ROOT / "e5").glob("samples*.json"), *(ROOT / f"e{i}" / "samples.json" for i in (6, 7, 8, 10))]:
        for v in json.loads(f.read_text(encoding="utf-8")).values():
            if isinstance(v, list):
                used |= {str(p[k]).lower() for p in v if isinstance(p, dict) for k in ("w_p", "w_a") if p.get(k)}
    assert len(used) > 600 and not set(w) & used
    main = json.loads(SAMPLES_V4.read_text(encoding="utf-8"))["main"][0]
    assert all(set(p) == set(main) and p["gloss_p"] and p["gloss_a"] and p["hints"] for p in PAIRS)


# ---------- 단계 ----------

def test_stage_matches_main_run():
    C = cells_v2("e13")
    assert len(C) == 240 and len({c["cell"] for c in C}) == 240 and Counter(c["format"] for c in C) == {"riddle": 120, "oneliner": 120}
    assert samples_file("e13") == SAMPLES_E13 and samples_file("main") == SAMPLES_V4
    assert "e13" in POS_CHECK_STAGES and "main" in POS_CHECK_STAGES and "e13" not in S4_STAGES
    assert PICK_ONLY_STAGES == ("e13",)  # 본 실행은 B1·B0·H를 그대로 만든다
    c = next(c for c in C if c["format"] == "oneliner")
    assert c["w_a"] in prompt_s1(c) and c["w_p"] not in prompt_s1(c).lower().split()  # 1단계는 w_p를 모른다
    s2 = s2_swap(dict(sentence=f"Everyone stopped to look at the {c['w_a']}."), c["w_a"], c["w_p"], "oneliner")
    assert c["w_p"] in prompt_s3(c, s2) and c["w_a"] not in prompt_s3(c, s2).lower().split()  # 3단계는 w_a를 모른다


def test_judge_skips_step2():
    from e5v2_judge2 import judge_items, targets

    class J:
        asked = []

        def ask(self, cid, prompt, **kw):
            self.asked.append(cid)
            return "3" if cid.startswith("funny") else "Yes"

    cand = pd.DataFrame([dict(cand_id="c#0", source="P", cell="x:riddle", pair_id="x", text="Q? A bagel.", pun_word="bagel",
                              w_a="beagle", text2="Q? A bagel.", pun_word2="bagel")]).set_index("cand_id")
    T = targets(cand, pd.DataFrame(dict(condition=["P1"], cell=["x:riddle"], cand_id=["c#0"])))
    I = judge_items(J(), T, step2=False)
    assert J.asked == ["works|c#0", "funny|c#0"] and I.works2.isna().all() and bool(I.works.iat[0])
    J.asked = []
    judge_items(J(), T)
    assert J.asked == ["works|c#0", "works2|c#0", "funny|c#0"]


# ---------- 분석 ----------

def toy():
    C = [dict(cell=f"{p}:{f}", pair_id=p, format=f, stratum=s) for p, s in (("a", "sub"), ("b", "indel")) for f in ("riddle", "oneliner")]
    works = {"a:riddle": [True, False, False, True], "a:oneliner": [True, None], "b:riddle": [False, True]}  # b:oneliner는 후보 없음
    cand = pd.DataFrame([dict(cand_id=f"{c}#{i}", source="P", cell=c, text=f"one two three {c} {i}") for c, v in works.items() for i in range(len(v))])
    items = pd.DataFrame([dict(cand_id=f"{c}#{i}", works=x, funny=3) for c, v in works.items() for i, x in enumerate(v)])
    picks = pd.DataFrame([dict(cell="a:riddle", cand_id="a:riddle#3", order="a:riddle#1 a:riddle#3 a:riddle#0 a:riddle#2"),
                          dict(cell="a:oneliner", cand_id="a:oneliner#1", order="a:oneliner#1 a:oneliner#0"),
                          dict(cell="b:riddle", cand_id=None, order="b:riddle#0 b:riddle#1"),
                          dict(cell="b:oneliner", cand_id=None, order="")])
    sel = pd.DataFrame([dict(condition=m, cell=c, cand_id=f"{c}#0") for m in ("P1", "P2") for c in works])
    return C, cand, picks, sel, items


def test_cell_table_rules():
    C, cand, picks, sel, items = toy()
    done = {c["cell"] for c in C}
    T = cell_table("e13", C, cand, done, picks, sel, items).set_index("cell")
    assert T.loc["a:riddle", ["pool", "P3", "shown_at"]].tolist() == [0.5, 1.0, 2]
    assert T.loc["a:oneliner", ["pool", "P3", "unparsed"]].tolist() == [0.5, 0.0, 1]  # 못 읽은 판정은 실패로 센다
    b = T.loc["b:riddle"]
    assert b.P3_fallback and b.P3_id in ("b:riddle#0", "b:riddle#1") and pd.isna(b.shown_at)  # 고르기 답이 없으면 무작위 후보
    assert T.loc["b:oneliner", ["n_cand", "pool", "P3"]].tolist() == [0, 0.0, 0.0] and not T.loc["b:oneliner", "P3_fallback"]
    again = cell_table("e13", C, cand, done, picks, sel, items).set_index("cell")
    assert again.equals(T)
    r = analyse(T.reset_index(), cand.set_index("cand_id").text, items.set_index("cand_id").funny)
    assert r["main"]["est"] == pytest.approx((0.5 - 0.5 + (b.P3 - 0.5) + 0) / 4)
    assert r["counts"] == dict(cells=4, candidates=8, empty_cells=1, underfilled=4, unparsed_judgements=1, P1_fallback=0, P2_fallback=0,
                               P3_fallback=1)


def test_refuses_unfinished_runs():
    C, cand, picks, sel, items = toy()
    with pytest.raises(ValueError, match="생성이 끝나지 않은 칸 1개"):
        cell_table("e13", C, cand, {c["cell"] for c in C[:3]}, picks, sel, items)
    with pytest.raises(ValueError, match="판정하지 않은 후보 1개"):
        cell_table("e13", C, cand, {c["cell"] for c in C}, picks, sel, items.iloc[1:])


def test_pass_rule():
    rng = np.random.default_rng(0)
    T = pd.DataFrame(dict(cell=range(240), pair_id=np.repeat(range(120), 2), pool=0.5, P3=(rng.random(240) < 0.7).astype(float),
                          P2=(rng.random(240) < 0.5).astype(float)))
    good, null = diff(T, "P3", "pool"), diff(T, "P2", "pool")
    assert good["lo"] > 0 > null["lo"] and good["pairs"] == 120 and good["cells"] == 240


def test_reproduces_main_run():
    """설계 0절과 2절에 적은 값이 같은 코드에서 나온다."""
    T, r = run("main", MAIN.name, "pythia-1.4b", "phi-4-4bit")
    f = lambda v: [round(v[k], 3) for k in ("est", "lo", "hi")]
    assert f(r["main"]) == [0.101, 0.020, 0.183] and f(r["secondary"]["P2-pool"]) == [0.088, -0.003, 0.173]
    assert f(diff(T[T.stratum != "d0"], "P3", "pool")) == [0.119, 0.013, 0.232]
    assert [r["rates"][k] for k in ("P1", "P2", "P3", "best")] == pytest.approx([0.6125, 0.7, 0.7125, 0.925])
    assert [round(r["methods"][m]["template_rate"], 3) for m in ("P1", "P3")] == [0.125, 0.212]
    assert r["methods"]["P3"]["overlap"] == pytest.approx(0.0375) and r["counts"]["P3_fallback"] == 0
