"""E12 학습 자료 (docs/E12_DESIGN.md 1절): SemEval 이형 말장난에서 한 줄 농담만 골라 뜻풀이를 붙이고 학습·검증으로 나눈다.

- 뜻풀이: SemEval-2017 과제 3의 정답 의미 표시(WordNet 3.0)에서 첫 의미의 정의.
- 시험용 80쌍(e7/samples.json test, e10/samples.json confirm)의 단어를 w_p나 w_a로 쓰는 문장은 뺀다(표제어 기준).
- 단어(표제어)를 나눠 쓰는 문장은 한 묶음으로 두고, 묶음째 학습이나 검증에 넣는다.
- 문장은 공개 저장소에 올리지 않는다. id·분할·뜻풀이만 커밋하고 GPU PC에서는 data/의 원자료로 다시 만든다(해시 확인).

사용: python -X utf8 experiments/e12_data.py
출력: e12/train_ids.csv, e12/data_config.json
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

from data import DATA, semeval_items
from e12 import DATA_CONFIG, E12_DIR, MAX_LEN, TRAIN_IDS, clean, load_rows, table_sha
from e5 import stable_seed, wordnet
from e5v2 import lemma_of, shape_reasons, wa_leak, words, wp_count
from rules import dump

ROOT = Path(__file__).resolve().parents[1]
GOLD = DATA / "pungen/data/semeval2017_task7/data/test/subtask3-heterographic-test.gold"
HELDOUT = (("e7/samples.json", "test"), ("e10/samples.json", "confirm"))
VAL_SHARE = 0.10


def heldout_words() -> set:
    return {str(p[k]).lower() for f, key in HELDOUT for p in json.loads((ROOT / f).read_text(encoding="utf-8"))[key] for k in ("w_p", "w_a")}


def gold_glosses() -> dict:
    """id → (w_p 정의, w_a 정의). 첫 번째로 찾아지는 의미를 쓴다. 없으면 None."""
    wn = wordnet()

    def first(keys):
        for k in keys.split(";"):
            try:
                return wn.lemma_from_key(k).synset().definition()
            except Exception:
                continue
        return None

    out = {}
    for line in GOLD.read_text(encoding="utf-8").splitlines():
        p = line.split()
        out[re.sub(r"_\d+$", "", p[0])] = (first(p[1]), first(p[2]))
    return out


def is_swifty(text: str, w_p: str) -> bool:
    """Tom Swifty와 그 꼴: Tom이 나오는 문장, 또는 따옴표나 쉼표 뒤에서 말한 방식을 -ly 부사 w_p로 쓰는 문장."""
    return bool(re.search(r"\btom\b", text, re.I)) or (w_p.endswith("ly") and bool(re.search(r"[\"',]", text)))


def components(rows: list[dict], lem: dict) -> list[list[int]]:
    """w_p나 w_a의 표제어를 나눠 쓰는 문장끼리 묶는다."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in rows:
        parent[find(lem[r["w_p"]])] = find(lem[r["w_a"]])
    g = {}
    for i, r in enumerate(rows):
        g.setdefault(find(lem[r["w_p"]]), []).append(i)
    return [g[k] for k in sorted(g)]


def main():
    G, H = gold_glosses(), heldout_words()
    items = semeval_items()
    lem = lemma_of({it.w_p for it in items} | {it.w_a for it in items if not it.meta["multiword"]} | H)
    HL = {lem[w] for w in H} | H
    drop, rows = Counter(), []
    for it in items:
        text = clean(it.text, it.start, it.end)
        gp, ga = G.get(it.id, (None, None))
        why = ("multiword" if it.meta["multiword"] else
               "heldout" if {it.w_p, it.w_a, lem[it.w_p], lem[it.w_a]} & HL else
               "tom_swifty" if is_swifty(text, it.w_p) else
               "long" if len(words(text)) > MAX_LEN else
               "shape" if shape_reasons(dict(sentence=text), "oneliner") else
               "no_gloss" if not gp or not ga else
               "rule" if wp_count(text, it.w_p) != 1 or wa_leak(text, it.w_a) else None)
        if why:
            drop[why] += 1
            continue
        rows.append(dict(id=it.id, w_p=it.w_p, w_a=it.w_a, gloss_p=gp, gloss_a=ga, text=text))
    comps = components(rows, lem)
    rng = np.random.default_rng(stable_seed("e12", "split"))
    val, n_val = set(), round(VAL_SHARE * len(rows))
    for i in rng.permutation(len(comps)):
        if len(val) + len(comps[i]) <= n_val:
            val |= set(comps[i])
        if len(val) == n_val:
            break
    for i, r in enumerate(rows):
        r["split"] = "val" if i in val else "train"
    E12_DIR.mkdir(exist_ok=True)
    pd.DataFrame(rows)[["id", "split", "gloss_p", "gloss_a"]].to_csv(TRAIN_IDS, index=False)
    n = Counter(r["split"] for r in rows)
    dump(DATA_CONFIG, dict(source="SemEval-2017 Task 7 heterographic (UKP 원문)", total=len(items), dropped=dict(drop), kept=len(rows),
                           split=dict(n), unique_pairs=len({(r["w_p"], r["w_a"]) for r in rows}), components=len(comps),
                           largest_component=max(map(len, comps)), heldout_words=len(H), max_words=MAX_LEN, val_share=VAL_SHARE,
                           seed='stable_seed("e12", "split")', table_sha256=table_sha(rows)))
    again = load_rows()  # 커밋한 id로 다시 만들어 해시를 확인한다
    assert len(again) == len(rows)
    print(f"{len(items)}개 중 {len(rows)}개 남김 {dict(n)}, 뺀 것 {dict(drop)}, 묶음 {len(comps)}개(가장 큰 것 {max(map(len, comps))})")


if __name__ == "__main__":
    main()
