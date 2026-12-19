"""E13 확인용 새 쌍 120개 (docs/E13_DESIGN.md 2절): sub 60, indel 60.

쌍 규칙은 본 실행(e5v4_pairs의 main)과 같다. E7 F0(원형, 접사 파생, 메타 단어)은 걸지 않는다.
지금까지 표본에 들어간 단어(E5·E6·E7·E8·E10의 모든 묶음, 프롬프트 예시)는 모두 뺀다. d0(발음이 같은 쌍)은 남은 것이 없어 넣지 않는다.
시드 stable_seed("e13", "samples").

사용: python -X utf8 experiments/e13_pairs.py
출력: e13/samples.json (커밋해서 고정)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

from baselines import W2V
from e10_pairs import USED, banned_words
from e5 import gloss_common, stable_seed
from e5v2 import SAMPLES_E13
from e5v4_pairs import NORM_MAX, PAIRS_V4, SUB_MAX, direction, primary, wn_pos

ROOT = Path(__file__).resolve().parents[1]
COUNTS = dict(sub=60, indel=60)


def banned() -> set:
    """e10_pairs가 뺀 단어에 E10 확인 쌍(E12 A/B에서 생성했다)을 더한다."""
    e10 = json.loads((ROOT / "e10" / "samples.json").read_text(encoding="utf-8"))["confirm"]
    return banned_words() | {p[k].lower() for p in e10 for k in ("w_p", "w_a")}


def main():
    from gensim.models import KeyedVectors
    from e5v2_pairs import hints_for
    Q = pd.read_csv(PAIRS_V4, keep_default_na=False)  # "null", "nan" 같은 낱말을 결측으로 읽지 않게
    used = banned()
    rng = np.random.default_rng(stable_seed("e13", "samples"))
    picks, taken = [], set()
    for s, n in COUNTS.items():
        k = 0
        for i in rng.permutation(Q.index[Q.stratum == s].to_numpy()):
            ab = {Q.a.iat[i].lower(), Q.b.iat[i].lower()}
            if ab & (used | taken):
                continue
            d = direction(Q.a.iat[i], Q.b.iat[i], rng)
            if d is None or not gloss_common(d[0]) or not gloss_common(d[1]):
                continue
            picks.append((i, d))
            taken |= ab
            k += 1
            if k == n:
                break
        if k < n:
            sys.exit(f"{s} 층이 {k}/{n}개뿐이다")
    print("word2vec GoogleNews 불러오는 중 (S3 힌트)", flush=True)
    kv = KeyedVectors.load_word2vec_format(str(W2V), binary=True, limit=1_000_000)
    rows = []
    for m, (i, (wp, wa)) in enumerate(picks):
        r = Q.iloc[i]
        gp, ga = gloss_common(wp), gloss_common(wa)
        rows.append(dict(pair_id=f"e13n{m:03d}", w_p=wp, w_a=wa, stratum=r.stratum, d_unit=float(r.d_unit),
                         d_feat=round(float(r.d_feat), 3), d_unit_norm=round(float(r.d_unit_norm), 3), cos=round(float(r.cos), 4),
                         pron_p=" ".join(primary(wp)), pron_a=" ".join(primary(wa)),
                         pos_p=gp[0], gloss_p=gp[1], pos_a=ga[0], gloss_a=ga[1], pos_set_p="".join(sorted(wn_pos(wp))),
                         hints=hints_for(kv, wp, wa)))
    out = dict(seed='stable_seed("e13", "samples")', source="e5/pairs_v4.csv (sub, indel)",
               rules=dict(pronunciation="CMUdict 첫 발음", sub_feature_max=SUB_MAX, norm_max=NORM_MAX, strata=list(COUNTS),
                          pos="w_a 흔한 뜻의 품사를 w_p가 가짐"),
               excluded_words=len(used), excluded_from=["e6_pairs.used_words()", *USED, "e10/samples.json"], confirm=rows)
    SAMPLES_E13.parent.mkdir(exist_ok=True)
    SAMPLES_E13.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"confirm {len(rows)}쌍:", " ".join(f"{p['w_p']}→{p['w_a']}" for p in rows))
    print("힌트 5개 미만", {p["pair_id"]: len(p["hints"]) for p in rows if len(p["hints"]) < 5})


if __name__ == "__main__":
    main()
