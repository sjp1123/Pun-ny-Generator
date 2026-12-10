"""E9 테스트 (docs/E9_DESIGN.md): yes/no 확률 정규화, A/B 문항 조립, 일치율, 칸 안 AUC. 판정기는 부르지 않는다."""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from e5_gen import yes_prob_from_top
from e9_judge import ab_agree, ab_rows, best_threshold, cell_auc_parts


def test_yes_prob_merges_variants():
    top = [("Yes", math.log(0.6)), (" yes", math.log(0.1)), ("No", math.log(0.2)), ("no.", math.log(0.05)), ("The", math.log(0.05))]
    r = yes_prob_from_top(top)
    assert r["p_yes"] == pytest.approx(0.7 / 0.95)
    assert r["mass"] == pytest.approx(0.95)
    assert r["top"] == "Yes"


def test_yes_prob_ignores_lookalikes_and_handles_missing():
    r = yes_prob_from_top([("<think>", -0.1), ("Not", -1.0), ("Yesterday", -2.0)])
    assert math.isnan(r["p_yes"]) and r["mass"] == 0
    assert math.isnan(yes_prob_from_top([])["p_yes"])


CFG = dict(new="cand_new", base="cand_base", side="new_side", new_name="x")


def frames(text_b="base sentence."):
    S = pd.DataFrame({"번호": [1], "쌍": ["a → b"], "w_p 뜻": ["gp"], "w_a 뜻": ["ga"], "A": [text_b], "B": ["new sentence."],
                      "답": ["b"], "근거": [""]})
    K = pd.DataFrame(dict(no=[1], cell=["p1:riddle"], format=["riddle"], pair_id=["p1"], cand_base=["b#0"], cand_new=["n#0"],
                          new_side=["B"]))
    C = pd.DataFrame(dict(cand_id=["b#0", "n#0"], text=["base sentence.", "new sentence."], pun_word=["Lush", None],
                          w_p=["lush", "lush"], w_a=["leash", "leash"]))
    return S, K, C


def test_ab_rows_maps_sides_and_answers():
    items, pairs = ab_rows("r", CFG, *frames())
    by = {i["item_id"]: i for i in items}
    assert pairs[0]["item_a"] == "ab:r:b#0" and pairs[0]["item_b"] == "ab:r:n#0"
    assert pairs[0]["choice"] == "B" and pairs[0]["new_side"] == "B"
    assert by["ab:r:b#0"]["source"] == "base" and by["ab:r:n#0"]["source"] == "new"
    assert by["ab:r:b#0"]["w_p"] == "Lush" and by["ab:r:n#0"]["w_p"] == "lush"  # pun_word가 없으면 w_p
    assert by["ab:r:n#0"]["g_p"] == "gp"


def test_ab_rows_stops_on_text_mismatch():
    with pytest.raises(ValueError):
        ab_rows("r", CFG, *frames(text_b="edited sentence."))


def test_ab_agree_counts_ties_and_missing_as_half():
    P = pd.DataFrame(dict(item_a=["a1", "a2", "a3", "a4", "a5"], item_b=["b1", "b2", "b3", "b4", "b5"],
                          choice=["A", "B", "A", "A", "="], round="r", pair_id="p"))
    s = pd.Series(dict(a1=0.9, b1=0.1, a2=0.9, b2=0.1, a3=0.5, b3=0.5, a4=np.nan, b4=0.2, a5=0.3, b5=0.1))
    D = ab_agree(P, s)
    assert list(D.agree) == [1.0, 0.0, 0.5, 0.5]  # '='는 뺀다


def test_cell_auc_only_within_cells():
    P = pd.DataFrame(dict(pair_id=["p", "p", "p", "q", "q"], cell=["c1", "c1", "c1", "c2", "c2"],
                          h_c=[1, 0, 0, 1, 1], s=[0.9, 0.2, 0.9, 0.1, 0.8]))
    g = cell_auc_parts(P)
    assert g.loc["p"].tot == 2 and g.loc["p"].win == 1.5  # c2는 실패 문장이 없어 짝이 없다
    assert "q" not in g.index


def test_best_threshold_separates():
    x = pd.Series([0.1, 0.2, 0.8, 0.9])
    y = pd.Series([0.0, 0.0, 1.0, 1.0])
    t = best_threshold(x, y)
    assert 0.2 < t <= 0.8
