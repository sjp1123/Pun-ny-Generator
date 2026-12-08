"""E7 F0 쌍 거르기와 표본 (docs/E7_DESIGN.md 7.1).

e5/pairs_v4.csv(sub·indel 층)에서 다음을 뺀 뒤, 층마다 섞어 파일럿 20쌍(sub 10, indel 10)과 시험 40쌍(sub 20, indel 20)을 뽑는다.
  쓴 단어: e5/samples*.json의 모든 묶음과 프롬프트 예시 단어(e6_pairs.used_words), E6 파일럿 10쌍(연구자가 생성 문장을 보았다).
           E6 시험 40쌍은 생성한 적이 없으므로 빼지 않는다(7.1의 결정).
  F0-1 원형: 두 단어 모두 spaCy 표제어 = 단어
  F0-2 접사 파생: 한 단어가 다른 단어에 src/e7.AFFIXES의 접사를 붙인 꼴 (연구자가 e7/f0_affix_excluded.csv를 훑어 확정, TODO)
  F0-3 뜻풀이: 두 단어 모두 e5.gloss_common이 있음. 방향은 e5v4_pairs.direction(w_a 흔한 뜻의 품사를 w_p가 가짐)
  F0-4 메타 단어: 한 단어가 pun·joke·wordplay이면 뺀다. F5의 메타 검사(7.6)에 늘 걸려 후보가 나올 수 없다(2026-12-08 추가)
시드 stable_seed("e7", "samples"). v2 대조군의 S3 힌트(word2vec 이웃)도 함께 적는다.
pilot_extra(24쌍, 2026-12-08 추가): 파일럿 A 1회차에서 말장난 가능 쌍이 11/20이라, 12절의 대응대로 파일럿 쌍을 늘린다.
  같은 순서로 이어서 뽑으므로 pilot과 test는 바뀌지 않는다. 시험 쌍과 단어가 겹치지 않는다.

사용: python -X utf8 experiments/e7_pairs.py
출력: e7/samples.json (커밋해서 고정), e7/f0_excluded.csv (원형·접사로 빠진 쌍과 이유)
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
from e7 import AFFIXES, E7_DIR, affix_derived

META_WORDS = {"pun", "puns", "joke", "jokes", "wordplay"}
from rules import lemmas

ROOT = Path(__file__).resolve().parents[1]
SPLITS = (("pilot", "e7p", dict(sub=10, indel=10)), ("test", "e7t", dict(sub=20, indel=20)),
          ("pilot_extra", "e7x", dict(sub=12, indel=12)))  # 파일럿 A 1회차 뒤 더함(9.3a·9.3b). 앞 두 묶음은 그대로 나온다


def main():
    from gensim.models import KeyedVectors
    from e5v2_pairs import hints_for
    Q = pd.read_csv(PAIRS_V4, keep_default_na=False)
    Q = Q[Q.stratum.isin(["sub", "indel"])].reset_index(drop=True)
    e6 = json.loads((ROOT / "e6" / "samples.json").read_text(encoding="utf-8"))
    banned = used_words() | {w.lower() for p in e6["pilot"] for w in (p["w_p"], p["w_a"])}
    lem = lemmas(set(Q.a.str.lower()) | set(Q.b.str.lower()))
    rows = []
    for r in Q.itertuples():
        a, b = r.a.lower(), r.b.lower()
        why = []
        if lem[a] != a or lem[b] != b:
            why.append("not_base_form")
        af = affix_derived(a, b)
        if {a, b} & META_WORDS:
            why.append("meta_word")
        if af:
            why.append(f"affix {af}")
        rows.append(dict(a=r.a, b=r.b, stratum=r.stratum, banned=bool({a, b} & banned), f0=";".join(why)))
    F = pd.DataFrame(rows)
    E7_DIR.mkdir(exist_ok=True)
    F[F.f0 != ""].to_csv(E7_DIR / "f0_excluded.csv", index=False)
    print(f"후보 {len(F)}쌍 (sub·indel). 쓴 단어로 빠짐 {int(F.banned.sum())}, F0로 빠짐 {int((F.f0 != '').sum())} "
          f"(원형 아님 {int(F.f0.str.contains('not_base').sum())}, 접사 {int(F.f0.str.contains('affix').sum())})", flush=True)

    rng = np.random.default_rng(stable_seed("e7", "samples"))
    pool = F[~F.banned & (F.f0 == "")]
    order = {s: iter(rng.permutation(pool.index[pool.stratum == s].to_numpy())) for s in ("sub", "indel")}
    taken, chosen = set(), {}
    for split, prefix, counts in SPLITS:
        picks = []
        for s, n in counts.items():
            k = 0
            for i in order[s]:
                a, b = F.a.iat[i], F.b.iat[i]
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
                print(f"경고: {split} {s} 층 {k}/{n}개만", flush=True)
        chosen[split] = (prefix, picks)
    print("word2vec GoogleNews 불러오는 중 (v2 대조군 S3 힌트)", flush=True)
    kv = KeyedVectors.load_word2vec_format(str(W2V), binary=True, limit=1_000_000)
    out = dict(seed='stable_seed("e7", "samples")', source="e5/pairs_v4.csv (sub, indel)",
               f0=dict(base_form="spaCy 표제어 = 단어", affixes=AFFIXES, affixes_confirmed_by_researcher=False,
                       gloss="e5.gloss_common (두 단어 모두)", direction="w_a 흔한 뜻의 품사를 w_p가 가짐",
                       meta_words=sorted(META_WORDS)),
               excluded=dict(used_words=int(F.banned.sum()), f0=int((F.f0 != "").sum())))
    Q4 = pd.read_csv(PAIRS_V4, keep_default_na=False)
    for split, (prefix, picks) in chosen.items():
        rows = []
        for m, (i, (wp, wa)) in enumerate(picks):
            r = Q4[(Q4.a == F.a.iat[i]) & (Q4.b == F.b.iat[i])].iloc[0]
            gp, ga = gloss_common(wp), gloss_common(wa)
            rows.append(dict(pair_id=f"{prefix}{m:03d}", w_p=wp, w_a=wa, stratum=r.stratum, d_unit=float(r.d_unit),
                             d_feat=round(float(r.d_feat), 3), d_unit_norm=round(float(r.d_unit_norm), 3), cos=round(float(r.cos), 4),
                             pron_p=" ".join(primary(wp)), pron_a=" ".join(primary(wa)),
                             pos_p=gp[0], gloss_p=gp[1], pos_a=ga[0], gloss_a=ga[1], pos_set_p="".join(sorted(wn_pos(wp))),
                             hints=hints_for(kv, wp, wa)))
        out[split] = rows
    (E7_DIR / "samples.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    for split, _, _ in SPLITS:
        print(split, " ".join(f"{p['w_p']}→{p['w_a']}" for p in out[split]))


if __name__ == "__main__":
    main()
