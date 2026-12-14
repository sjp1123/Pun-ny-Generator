"""E10 확인 쌍 (docs/E10_DESIGN.md 4절): 새 40쌍(sub 20, indel 20). 판정기 확인 A/B 평가지에만 쓴다.

e8_pairs.py와 같은 방식이다. e5/pairs_v4.csv에서 지금까지 쓴 단어를 모두 빼고(E5~E8의 모든 표본, E7 시험 쌍 포함),
E7 F0(원형, 접사 파생, 메타 단어)를 건다. 방향은 e5v4_pairs.direction, 뜻풀이는 두 단어 모두 e5.gloss_common.
v2의 S3 힌트(word2vec 이웃)를 함께 적는다. 시드 stable_seed("e10", "samples"). E7 시험 40쌍은 E11을 위해 남긴다.

사용: python -X utf8 experiments/e10_pairs.py
출력: e10/samples.json (커밋해서 고정). e8_generate.py --split e10이 "confirm"을 읽는다.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

from baselines import W2V
from e5 import gloss_common, stable_seed
from e5v4_pairs import PAIRS_V4, direction, primary, wn_pos
from e6_pairs import used_words
from e7 import AFFIXES, affix_derived
from e7_pairs import META_WORDS
from rules import lemmas

ROOT = Path(__file__).resolve().parents[1]
E10_DIR = ROOT / "e10"
COUNTS = dict(sub=20, indel=20)
USED = ("e6/samples.json", "e7/samples.json", "e8/samples.json")


def banned_words() -> set:
    banned = used_words()
    for f in USED:
        for v in json.loads((ROOT / f).read_text(encoding="utf-8")).values():
            if isinstance(v, list):
                banned |= {str(p[k]).lower() for p in v if isinstance(p, dict) for k in ("w_p", "w_a") if p.get(k)}
    return banned


def main():
    from gensim.models import KeyedVectors
    from e5v2_pairs import hints_for
    Q = pd.read_csv(PAIRS_V4, keep_default_na=False)
    Q = Q[Q.stratum.isin(["sub", "indel"])].reset_index(drop=True)
    banned = banned_words()
    lem = lemmas(set(Q.a.str.lower()) | set(Q.b.str.lower()))
    ok = []
    for i, r in Q.iterrows():
        a, b = r.a.lower(), r.b.lower()
        if {a, b} & banned or lem[a] != a or lem[b] != b or affix_derived(a, b) or {a, b} & META_WORDS:
            continue
        ok.append(i)
    rng = np.random.default_rng(stable_seed("e10", "samples"))
    picks, taken = [], set()
    for s, n in COUNTS.items():
        k = 0
        for i in rng.permutation([j for j in ok if Q.stratum.iat[j] == s]):
            a, b = Q.a.iat[i], Q.b.iat[i]
            if {a.lower(), b.lower()} & taken:
                continue
            d = direction(a, b, rng)
            if d is None or not gloss_common(d[0]) or not gloss_common(d[1]):
                continue
            picks.append((i, d))
            taken |= {a.lower(), b.lower()}
            k += 1
            if k == n:
                break
        if k < n:
            print(f"경고: {s} 층 {k}/{n}개만", flush=True)
    print("word2vec GoogleNews 불러오는 중 (v2 S3 힌트)", flush=True)
    kv = KeyedVectors.load_word2vec_format(str(W2V), binary=True, limit=1_000_000)
    rows = []
    for m, (i, (wp, wa)) in enumerate(picks):
        r = Q.iloc[i]
        gp, ga = gloss_common(wp), gloss_common(wa)
        rows.append(dict(pair_id=f"e10p{m:03d}", w_p=wp, w_a=wa, stratum=r.stratum, d_unit=float(r.d_unit),
                         d_feat=round(float(r.d_feat), 3), d_unit_norm=round(float(r.d_unit_norm), 3), cos=round(float(r.cos), 4),
                         pron_p=" ".join(primary(wp)), pron_a=" ".join(primary(wa)),
                         pos_p=gp[0], gloss_p=gp[1], pos_a=ga[0], gloss_a=ga[1], pos_set_p="".join(sorted(wn_pos(wp))),
                         hints=hints_for(kv, wp, wa)))
    out = dict(seed='stable_seed("e10", "samples")', source="e5/pairs_v4.csv (sub, indel)",
               f0=dict(base_form=True, affixes=AFFIXES, meta_words=sorted(META_WORDS)), excluded_words=len(banned),
               excluded_from=["e6_pairs.used_words()", *USED], confirm=rows)
    E10_DIR.mkdir(exist_ok=True)
    (E10_DIR / "samples.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"confirm {len(rows)}쌍:", " ".join(f"{p['w_p']}→{p['w_a']}" for p in rows))


if __name__ == "__main__":
    main()
