"""E10 테스트 (docs/E10_DESIGN.md): A/B 확률, 두 순서 점수, p3 예시 묶음, 확인 평가지(반복), 답 읽기. 판정기는 부르지 않는다."""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from e5_gen import option_prob_from_top
from e10_judge import (N_EX, N_REPEAT, agree_frame, answers, build_sheet, order_logit, pair_logit_score, pair_score,
                       parse_choice, pick_examples, pointwise_sx, self_agreement)


def test_option_prob_merges_letter_variants():
    top = [("A", math.log(0.5)), (" a", math.log(0.1)), ("B.", math.log(0.2)), ("**", math.log(0.15)), ("And", math.log(0.05))]
    r = option_prob_from_top(top, "a", "b")
    assert r["p"] == pytest.approx(0.6 / 0.8)
    assert r["lp1"] == pytest.approx(math.log(0.6)) and r["lp2"] == pytest.approx(math.log(0.2))
    assert r["floor"] == pytest.approx(math.log(0.05))
    assert option_prob_from_top([("A", -0.1)], "a", "b")["lp2"] is None


def test_position_bias_cancels_over_two_orders():
    # 자리 A를 늘 같은 만큼 더 좋아하면 두 순서 평균은 0.5 (x와 y에 대한 판단이 없다)
    assert pair_logit_score(2.0, 2.0) == pytest.approx(0.5)
    # 자리 편향 2.0 위에 x 선호 1.0: x가 A일 때 3.0, y가 A일 때 1.0 → 로그 오즈 1.0
    assert pair_logit_score(3.0, 1.0) == pytest.approx(1 / (1 + math.exp(-1.0)))
    assert pair_logit_score(float("nan"), 1.0) == pytest.approx(1 / (1 + math.exp(1.0)))
    assert math.isnan(pair_logit_score(float("nan"), float("nan")))
    assert pair_score(1.0, 1.0) == 0.5 and pair_score(1.0, 0.0) == 1.0


def test_order_logit_uses_floor_for_missing_letter():
    z, bound = order_logit(dict(lp_a=-0.01, lp_b=None, floor=-12.0))
    assert z == pytest.approx(11.99) and bound
    z, bound = order_logit(dict(lp_a=-1.0, lp_b=-0.5, floor=-12.0))
    assert z == pytest.approx(-0.5) and not bound
    assert math.isnan(order_logit(dict(lp_a=None, lp_b=None, floor=-3.0))[0])


def test_parse_choice_takes_last_letter():
    assert parse_choice("A is weaker, so B") == "B"
    assert parse_choice("**A**") == "A"
    assert parse_choice("Both work.") is None


def dev_table():
    rows = []
    for i in range(40):
        rows.append(dict(cmp_id=f"ab:r:{i}", set="ab", pair_id=f"p{i % 10}", fold=(i % 10) % 5, correct="xy"[i % 2],
                         note="" if i % 7 == 0 else f"근거 {i}", text_x=f"x{i}", text_y=f"y{i}", w_p="w", w_a="v", g_p="", g_a=""))
    rows.append(dict(cmp_id="e5:a|b", set="e5", pair_id="p0", fold=0, correct="x", note=np.nan, text_x="a", text_y="b",
                     w_p="w", w_a="v", g_p="", g_a=""))
    return pd.DataFrame(rows)


def test_examples_come_from_other_folds_and_balance_answers():
    D = dev_table()
    for k in range(5):
        ex = pick_examples(D, D.fold != k, f"dev:{k}")
        assert len(ex) == N_EX
        assert all(e["fold"] != k and e["set"] == "ab" and e["note"] for e in ex)
        assert sorted(e["correct"] for e in ex) == ["x", "x", "x", "y", "y", "y"]
    assert [e["cmp_id"] for e in pick_examples(D, D.fold != 0, "dev:0")] == [e["cmp_id"] for e in pick_examples(D, D.fold != 0, "dev:0")]


def test_agreement_counts_ties_and_missing_as_half():
    D = pd.DataFrame(dict(cmp_id=["a", "b", "c", "d"], correct=["x", "y", "x", "x"]))
    A = agree_frame(D, pd.Series({"a": 0.8, "b": 0.8, "c": 0.5}))
    assert A.agree.tolist() == [1.0, 0.0, 0.5, 0.5]
    s = pointwise_sx(pd.DataFrame(dict(cmp_id=["a", "b"], x=["i1", "i3"], y=["i2", "i4"])),
                     pd.Series({"i1": 0.9, "i2": 0.2, "i3": np.nan, "i4": 0.4}))
    assert s.tolist() == [1.0, 0.5]


def fake_candidates(n_cells=80, n=10):
    rows = []
    for c in range(n_cells):
        pid, fmt = f"e10p{c // 2:03d}", ("riddle", "oneliner")[c % 2]
        for k in range(n):
            rows.append(dict(cand_id=f"g:{pid}:{fmt}#{k}", cell=f"{pid}:{fmt}", pair_id=pid, format=fmt, text=f"{pid} {fmt} 문장 {k}",
                             pun_word="w", w_p="w", w_a="v"))
    return pd.DataFrame(rows)


def test_sheet_has_160_originals_and_20_swapped_repeats():
    C = fake_candidates()
    S, K = build_sheet(C, {})
    S, K = pd.DataFrame(S), pd.DataFrame(K)
    assert len(S) == 180 and K.repeat_of.notna().sum() == N_REPEAT
    O = K[K.repeat_of.isna()]
    used = pd.concat([O.cand_a, O.cand_b])
    assert used.is_unique  # 한 칸 안에서도, 칸끼리도 후보가 겹치지 않는다
    assert O.groupby("cell").size().eq(2).all()
    for r in K[K.repeat_of.notna()].itertuples():
        o = K[K.no == int(r.repeat_of)].iloc[0]
        assert (r.cand_a, r.cand_b) == (o.cand_b, o.cand_a)  # A/B만 바뀜
        assert r.no - o.no >= 20  # 원 문항보다 충분히 뒤
        assert S.loc[S["번호"] == r.no, "A"].iat[0] == S.loc[S["번호"] == o.no, "B"].iat[0]
    S2, K2 = build_sheet(C, {})
    assert pd.DataFrame(K2).equals(K)  # 고정 시드


def test_answers_drop_ties_and_read_repeats():
    S = pd.DataFrame({"번호": [1, 2, 3, 4, 5], "답": ["A", "=", "b", " B ", "A"]})
    K = pd.DataFrame(dict(no=[1, 2, 3, 4, 5], repeat_of=[np.nan, np.nan, np.nan, 1, 3]))
    dec, R, n_tie = answers(S, K)
    assert dec.cmp_id.tolist() == ["c:1", "c:3"] and dec.correct.tolist() == ["x", "y"] and n_tie == 1
    sa = self_agreement(R)
    # 4번은 1번(A)의 반복이고 B를 골랐다 → 같은 문장. 5번은 3번(B)의 반복이고 A → 같은 문장
    assert sa["both_decided"] == 2 and sa["same"] == 1.0
