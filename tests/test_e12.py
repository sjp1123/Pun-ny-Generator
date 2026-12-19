"""E12 테스트 (docs/E12_DESIGN.md): 학습 표의 분리, 프롬프트 가리기, DPO 기울기, 베끼기 검사, 점검 기준, 평가지와 채점.
모델은 내려받지 않고 아주 작은 무작위 OLMo 2를 만들어 쓴다."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import e12
from e12 import answer_logps, clean, copies, dpo_backward, dpo_weight, encode, gram_index, keep_reject, pun_prompt, v5_check
from e12_ab import build_sheet, result
from e12_train import GATES, attention_modules, check_metrics, eval_steps, lr_at, pick_step, schedule, sft_backward

ROOT = Path(__file__).resolve().parents[1]
HAS_DATA = (ROOT / "data" / "gppl").exists() and (ROOT / "data" / "pungen").exists()


# ---------------------------------------------------------------- 자료
@pytest.mark.skipif(not HAS_DATA, reason="data/ 없음")
def test_split_shares_no_word_with_val_or_heldout_pairs():
    from e12_data import heldout_words
    from e5v2 import lemma_of
    R = e12.load_rows()  # 커밋한 해시와 같은지도 확인한다
    H = heldout_words()
    lem = lemma_of({r[k] for r in R for k in ("w_p", "w_a")} | H)
    W = {s: {lem[r[k]] for r in R if r["split"] == s for k in ("w_p", "w_a")} for s in ("train", "val")}
    assert not W["train"] & W["val"]
    assert not (W["train"] | W["val"]) & {lem[w] for w in H}
    assert len(H) == 160 and 0.08 < sum(r["split"] == "val" for r in R) / len(R) < 0.12
    for r in R:
        assert "?" not in r["text"] and r["text"][-1] in ".!\"'”’)" and r["gloss_p"] and r["gloss_a"]


def test_committed_ids_have_no_sentences():
    assert list(pd.read_csv(e12.TRAIN_IDS).columns) == ["id", "split", "gloss_p", "gloss_a"]


def test_clean_unquotes_pun_word_and_adds_period():
    t = "My bread shop only hires ''dough'' experts"
    i = t.index("dough")
    assert clean(t, i, i + 5) == "My bread shop only hires dough experts."
    t = "The sign said 'no entry'."
    assert clean(t, 15, 17) == t


# ---------------------------------------------------------------- 프롬프트와 손실
class FakeTok:
    """글자 하나가 토큰 하나."""
    eos_token_id = 1

    def apply_chat_template(self, msgs, add_generation_prompt=True, return_dict=True):
        return dict(input_ids=[2 + ord(c) % 60 for c in msgs[0]["content"]] + [0])

    def __call__(self, s, add_special_tokens=False):
        return dict(input_ids=[2 + ord(c) % 60 for c in s])


@pytest.fixture(scope="module")
def tiny():
    import torch
    from transformers import Olmo2Config, Olmo2ForCausalLM
    torch.manual_seed(0)
    return Olmo2ForCausalLM(Olmo2Config(vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4,
                                        num_key_value_heads=2, max_position_embeddings=256, pad_token_id=0, bos_token_id=0, eos_token_id=1))


def test_only_answer_tokens_are_scored(tiny):
    import torch
    p, a = encode(FakeTok(), "ask", "answer")
    assert a[-1] == 1 and len(a) == len("answer") + 1 and encode(FakeTok(), "ask", "answer", eos=False)[1] == a[:-1]
    with torch.no_grad():
        got = answer_logps(tiny, p, a)
        full = torch.log_softmax(tiny(torch.tensor([p + a])).logits[0].float(), -1)
    want = [float(full[len(p) - 1 + i, t]) for i, t in enumerate(a)]
    assert len(got) == len(a) and np.allclose(got.numpy(), want, atol=1e-5)


def test_template_match_detects_missing_end_token():
    from e12 import template_matches

    class Chat(FakeTok):
        end = [1]

        def apply_chat_template(self, msgs, add_generation_prompt=False, return_dict=True):
            ids = super().apply_chat_template(msgs[:1])["input_ids"]
            return dict(input_ids=ids + (self(msgs[1]["content"])["input_ids"] + self.end if len(msgs) > 1 else []))

    assert template_matches(Chat())
    bad = Chat()
    bad.end = [7]
    assert not template_matches(bad)


def test_dpo_weight_matches_hand_value():
    loss, w = dpo_weight(-10.0, -12.0, -11.0, -11.0, 0.1)  # Δ = 1 − (−1) = 2 → β·Δ = 0.2
    assert loss == pytest.approx(math.log(1 + math.exp(-0.2))) and w == pytest.approx(1 / (1 + math.exp(0.2)))
    assert dpo_weight(0.0, 1e6, 0.0, 0.0, 0.1) == (pytest.approx(1e5), pytest.approx(1.0))


def test_dpo_backward_equals_autograd(tiny):
    import torch
    c, r = encode(FakeTok(), "ask", "human pun"), encode(FakeTok(), "ask", "model text")
    beta, lam, rc, rr = 0.1, 1.0, -30.0, -42.0
    tiny.zero_grad()
    out = dpo_backward(tiny, c, r, rc, rr, beta, lam, scale=0.25)
    got = [p.grad.clone() for p in tiny.parameters()]
    tiny.zero_grad()
    lp = answer_logps(tiny, *c)
    d = (lp.sum() - rc) - (answer_logps(tiny, *r).sum() - rr)
    dpo = -torch.nn.functional.logsigmoid(beta * d)
    (0.25 * (dpo + lam * -lp.mean())).backward()
    assert out["dpo"] == pytest.approx(float(dpo), abs=1e-5) and out["margin"] == pytest.approx(float(d), abs=1e-4)
    for g, p in zip(got, tiny.parameters()):
        assert torch.allclose(g, p.grad, atol=1e-6)
    tiny.zero_grad()


def test_sft_backward_is_token_mean_over_batch(tiny):
    import torch
    B = [encode(FakeTok(), "ask", "short"), encode(FakeTok(), "ask", "a longer answer")]
    tiny.zero_grad()
    loss = sft_backward(tiny, B)
    with torch.no_grad():
        want = -sum(float(answer_logps(tiny, *b).sum()) for b in B) / sum(len(b[1]) for b in B)
    assert loss == pytest.approx(want, abs=1e-5)
    tiny.zero_grad()


def test_lora_targets_attention_only(tiny):
    assert attention_modules(tiny) == ["q_proj", "k_proj", "v_proj", "o_proj"]


def test_prompt_contains_both_words_and_keeps_other_braces():
    s = pun_prompt("bagel", "beagle", "a ring-shaped roll", "a small {hound}")
    assert s.count('"bagel"') == 2 and s.count('"beagle"') == 2 and "{hound}" in s and "{w_p}" not in s


# ---------------------------------------------------------------- 걸음 계획
def test_schedule_covers_every_example_each_epoch():
    S = schedule(10, 4, 2, "sft", 1)
    assert len(S) == 6 and sorted(sum(S[:3], [])) == list(range(10)) == sorted(sum(S[3:], []))
    assert S == schedule(10, 4, 2, "sft", 1) and S != schedule(10, 4, 2, "sft", 2)
    assert eval_steps(610, 4, 5, 2)[-1] == 153 * 5 and len(eval_steps(610, 4, 5, 2)) == 10
    assert lr_at(0, 100, 1.0) == pytest.approx(0.2) and lr_at(4, 100, 1.0) == 1.0 and lr_at(99, 100, 1.0) < 0.01


def test_pick_step_takes_last_point_within_tolerance():
    ev = [[0, 2.0, None, 0.0], [10, 2.1, 0.8, 1.0], [20, 2.19, 0.9, 2.0], [30, 2.5, 0.95, 3.0]]
    assert pick_step(ev, 2.0, 1.10) == 20
    assert pick_step([ev[0], ev[3]], 2.0, 1.10) is None


# ---------------------------------------------------------------- 검사
def test_copy_check_needs_six_words_in_a_row():
    idx = gram_index(["Sick fish always go straight to the sturgeon."])
    assert copies("My sick fish always go straight to bed.", idx)
    assert not copies("Sick fish always go straight home.", idx)


def test_v5_check_uses_v2_rules_plus_copy():
    g = dict(w_p="bagel", w_a="beagle", g_p="a ring-shaped bread roll", g_a="a small hound with a smooth coat")
    idx = gram_index(["The baker took his loyal bagel for a walk."])
    ok = v5_check("The baker walks his bagel every morning.", **g, index=idx)
    assert ok["ok"] and ok["text"].endswith("morning.")
    bad = lambda s, **k: v5_check(s, **g, index=idx, **k)["reasons"]
    assert bad("The baker took his loyal bagel for a run.") == ["human_copy"]
    assert "wa_leak" in bad("The bagel chased a beagle.") and "wp_count" in bad("The baker walks.")
    assert "shape" in bad("What does a baker walk? A bagel.") and bad("One line.\nTwo lines.") == ["shape"]
    assert "duplicate" in bad("The baker walks his bagel every morning.", seen={"the baker walks his bagel every morning"})


def test_rejects_drop_copies_and_empty():
    h = "Sick fish always go straight to the sturgeon."
    assert not keep_reject(h, "") and not keep_reject(h, h.lower()) and not keep_reject(h, "Sick fish always go straight home.")
    assert keep_reject(h, "The sturgeon operated on the patient.")


def test_check_metrics_gates():
    T = pd.DataFrame(dict(ok=[True] * 4 + [False] * 6, train_copy=[True] + [False] * 9, opening=["a b c"] * 2 + [f"x {i} y" for i in range(8)]))
    m = check_metrics(T)
    assert m["passed"] and m["rule_ok"] == 0.4 and m["top_opening"] == 0.2
    assert not check_metrics(T.assign(train_copy=[True] * 2 + [False] * 8))["passed"] and GATES["train_copy_max"] == 0.10


# ---------------------------------------------------------------- 평가지
def fake_cands(m: str, n_pairs=40, n=10, short=()):
    return pd.DataFrame([dict(cand_id=f"{m}:p{i:03d}:oneliner#{k}", cell=f"p{i:03d}:oneliner", pair_id=f"p{i:03d}", text=f"{m} sentence {i} {k}.")
                         for i in range(n_pairs) for k in range(1 if i in short else n)])


def fake_pairs(n=40):
    return {f"p{i:03d}": dict(pair_id=f"p{i:03d}", w_p="a", w_a="b", gloss_p="x", gloss_a="y", stratum="sub" if i % 2 else "indel") for i in range(n)}


def test_sheet_has_80_items_and_key_matches():
    S, K, short = build_sheet(fake_cands("v2"), fake_cands("v5"), fake_pairs())
    assert len(S) == len(K) == 80 and not short
    for s, k in zip(S, K):
        v5, v2 = (s["A"], s["B"]) if k["v5_side"] == "A" else (s["B"], s["A"])
        assert v5.startswith("v5") and v2.startswith("v2") and s["번호"] == k["no"]
    assert pd.DataFrame(K).groupby("cell").size().eq(2).all() and pd.DataFrame(K).cand_v5.is_unique and pd.DataFrame(K).cand_v2.is_unique
    assert 25 <= sum(k["v5_side"] == "A" for k in K) <= 55
    assert not any("v5_side" in s or "cand_v5" in s for s in S)
    S2, _, short = build_sheet(fake_cands("v2"), fake_cands("v5", short=(3,)), fake_pairs())
    assert len(S2) == 79 and short == [dict(cell="p003:oneliner", v2=10, v5=1)]


def test_result_counts_v5_side_and_drops_ties():
    S, K, _ = build_sheet(fake_cands("v2"), fake_cands("v5"), fake_pairs())
    S, K = pd.DataFrame(S), pd.DataFrame(K)
    other = {"A": "B", "B": "A"}
    S["답"] = [k if i % 4 else other[k] for i, k in enumerate(K.v5_side)]  # 75%는 v5
    r = result(S, K)
    assert r["all"]["share_v5"] == 0.75 and r["passed"]
    S.loc[:19, "답"] = "="
    assert result(S, K)["all"]["decided"] == 60 and result(S, K)["ties"] == 20
    S["답"] = [k if i % 2 else other[k] for i, k in enumerate(K.v5_side)]
    assert not result(S, K)["passed"]


def test_generator_signature_keeps_old_defaults():
    import inspect
    from e5_gen import Generator
    assert inspect.signature(Generator.__init__).parameters["adapter"].default is None


def test_heldout_pairs_were_never_used():
    P = json.loads((ROOT / "e10" / "samples.json").read_text(encoding="utf-8"))["confirm"]
    assert len(P) == 40 and not (ROOT / "results" / "e10" / "confirm").exists()
