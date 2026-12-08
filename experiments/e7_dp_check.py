"""E7 8.2: Δ_p 검증 (docs/E7_DESIGN.md). E5 본 실행에서 연구자가 평가한 P 문장 268개로 한 번만 잰다.

Δ_p의 식은 src/e7.py(7.7 그대로). 구절은 v2의 보호 구간(수수께끼형은 답, 한 줄형은 w_p 두 단어 앞부터 끝).
기준 (실행 전 고정, 8.2): 칸 안 AUC(혼합 칸만)가 (a)에 대해 ≥ 0.60이고 (c)에 대해 ≥ 0.58이면 통과.
함께 적는 것 (판정에 쓰지 않음): 혼합 칸 수, 전체 AUC, Δ_p가 정의되지 않은 문장 수(앞글이 빔),
  같은 문장의 −S_←(청자 π) AUC (8.2의 추가 주의: 이미 본 값).
판정에 쓰는 값은 이 스크립트의 첫 실행 결과다. 다시 돌려도 같은 값이 나오지만 식·기준을 바꿔 다시 재지 않는다.

사용 (청자 모델이 있는 GPU PC): python -X utf8 experiments/e7_dp_check.py
      (코드 시험만) --model pythia-160m --out-tag test  → 결과 폴더 이름에 -test, 판정에 쓰지 않음
출력: results/e7/dp_check[-<tag>]/ rows.csv, metrics.json, config.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

from data import RESULTS
from e5 import write_config
from e7 import NEUTRAL, delta_p, split_e5
from rules import dump

A5 = RESULTS / "e5" / "main" / "olmo-2-0325-32b-instruct-4bit" / "A_pythia-1.4b"
AUC_A_MIN, AUC_C_MIN = 0.60, 0.58


def auc(s, y) -> float:
    s, y = np.asarray(s, float), np.asarray(y, float)
    ok = ~(np.isnan(s) | np.isnan(y))
    s, y = s[ok], y[ok]
    p, n = s[y == 1], s[y == 0]
    return np.nan if not len(p) or not len(n) else float((p[:, None] > n[None, :]).mean() + 0.5 * (p[:, None] == n[None, :]).mean())


def in_cell(D: pd.DataFrame, col: str, lab: str) -> tuple[float, int]:
    """혼합 칸(라벨이 0과 1을 다 가진 칸)마다 AUC를 내고 평균한다."""
    v = [auc(g[col], g[lab]) for _, g in D.groupby("cell")]
    v = [x for x in v if not np.isnan(x)]
    return (float(np.mean(v)) if v else np.nan), len(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="pythia-1.4b")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-tag", default=None)
    a = ap.parse_args()
    from lmscore import LMScorer
    out = RESULTS / "e7" / ("dp_check" + (f"-{a.out_tag}" if a.out_tag else ""))
    out.mkdir(parents=True, exist_ok=True)
    K = pd.read_csv(A5 / "human" / "key.csv")
    C = pd.read_csv(A5 / "human" / "answers_cells.csv")
    cand = pd.read_csv(A5.parent / "candidates.csv").set_index("cand_id")
    X = pd.read_csv(A5 / "scores.csv").drop_duplicates("cand_id").set_index("cand_id")
    D = K[(K.sheet == "cells") & (K.source == "P")].merge(C, left_on="no", right_on="번호")
    yes = lambda s: s.astype(str).str.strip().str.upper().eq("Y").astype(float)
    D["h_a"], D["h_b"], D["h_c"] = yes(D["(a) w_p 뜻으로 말이 됨"]), yes(D["(b) w_a로 읽어도 말이 됨"]), yes(D["(c) 성공한 말장난"])
    sc = LMScorer(a.model, a.device)
    rows = []
    for r in D.itertuples():
        c = cand.loc[r.cand_id]
        sp = split_e5(c.text, int(c.start), int(c.end), c.format)
        res = delta_p(sc, sp)
        rows.append(dict(cand_id=r.cand_id, cell=r.cell, format=c.format, prev=sp.prev, front=sp.front, cont=sp.cont,
                         attached=sp.attached, h_a=r.h_a, h_b=r.h_b, h_c=r.h_c, neg_S_left=-float(X.S_left.get(r.cand_id, np.nan)), **res))
    R = pd.DataFrame(rows)
    R.to_csv(out / "rows.csv", index=False)
    ca, na = in_cell(R, "dp", "h_a")
    cc, nc = in_cell(R, "dp", "h_c")
    res = dict(n=len(R), dp_undefined=int(R.dp.isna().sum()),
               in_cell=dict(a=dict(auc=ca, mixed_cells=na), c=dict(auc=cc, mixed_cells=nc)),
               pooled=dict(a=auc(R.dp, R.h_a), b=auc(R.dp, R.h_b), c=auc(R.dp, R.h_c)),
               neg_S_left_pooled=dict(a=auc(R.neg_S_left, R.h_a), c=auc(R.neg_S_left, R.h_c)),
               criteria=dict(a_min=AUC_A_MIN, c_min=AUC_C_MIN),
               passed=bool(ca >= AUC_A_MIN and cc >= AUC_C_MIN), valid_run=a.out_tag is None and a.model == "pythia-1.4b")
    dump(out / "metrics.json", res)
    write_config(out, dict(model=sc.name, device=sc.device, neutral=NEUTRAL, formula="src/e7.py delta_p, docs/E7_DESIGN.md 7.7",
                           criteria=res["criteria"], test_run=not res["valid_run"]))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
