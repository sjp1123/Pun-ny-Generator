"""E13 분석 (docs/E13_DESIGN.md 1절): 생성 모델이 고른 문장이 같은 칸의 후보 평균보다 나은가.

  주 비교  d_c = (P3의 성립) − (칸 c의 규칙 통과 후보 전체의 성립 비율). 칸 평균, 쌍 묶음 재표집 5,000회, 95% 백분위 구간.
           하한 > 0이면 통과(최종 모델 = 생성 모델 선택), 아니면 탈락(최종 모델 = 무작위 선택).
  보조     P2(청자) − 후보 평균, P3 − P2, 형식별·층별, 웃김, template rate, distinct-2, overlap rate, 보여 준 자리. 판정에 쓰지 않는다.
  빠지는 칸(4절): 후보가 없는 칸은 차이 0. 고르기 답을 못 읽은 칸은 고정 시드 무작위 후보. 판정 답을 못 읽은 문장은 0.
생성이나 판정이 덜 끝났으면 계산하지 않고 멈춘다(중간 결과를 보지 않도록).

사용: python -X utf8 experiments/e13_report.py
      --stage main   본 실행 자료로 설계 0절의 값을 다시 낸다(파일을 쓰지 않는다)
출력: results/e5/e13/<gen>/A_<model>/report/ cells.csv, metrics.json, table.md, config.json
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

from e5 import stable_seed, stage_dir, write_config
from e5_select import distinct2, template_rate
from e5v2 import cells_v2
from e5v2_main_report import reps_cluster, to01
from rules import SEED, dump

METHODS = dict(P1="무작위 선택", P2="청자 모델 선택", P3="생성 모델 선택")


def cell_table(stage: str, C: list[dict], cand: pd.DataFrame, done: set, picks: pd.DataFrame, sel: pd.DataFrame,
               items: pd.DataFrame) -> pd.DataFrame:
    """칸마다 후보 평균 성립과 세 방법이 고른 후보. 덜 끝난 칸이나 판정하지 않은 후보가 있으면 ValueError."""
    P = cand[cand.source == "P"]
    lost = [c["cell"] for c in C if c["cell"] not in done]
    if lost:
        raise ValueError(f"생성이 끝나지 않은 칸 {len(lost)}개: {lost[:3]}")
    P = P[P.cell.isin({c["cell"] for c in C})]
    unjudged = set(P.cand_id) - set(items.cand_id)
    if unjudged:
        raise ValueError(f"판정하지 않은 후보 {len(unjudged)}개: {sorted(unjudged)[:3]}")
    raw = items.set_index("cand_id").works.map(to01)
    works = raw.fillna(0.0)
    pk = picks.set_index("cell")
    chosen = {m: sel[sel.condition == m].set_index("cell").cand_id for m in ("P1", "P2")}
    rows = []
    for c in C:
        ids = P[P.cell == c["cell"]].cand_id.tolist()
        r = dict(cell=c["cell"], pair_id=c["pair_id"], format=c["format"], stratum=c["stratum"], n_cand=len(ids),
                 unparsed=int(raw.loc[ids].isna().sum()), pool=float(works.loc[ids].mean()) if ids else 0.0)
        for m in METHODS:
            cid = pk.cand_id.get(c["cell"]) if m == "P3" else chosen[m].get(c["cell"])
            r[f"{m}_fallback"] = bool(ids) and not isinstance(cid, str)
            if r[f"{m}_fallback"]:
                rng = np.random.default_rng(stable_seed(stage, f"{m}fallback", c["cell"]))
                cid = ids[int(rng.integers(len(ids)))]
            r[f"{m}_id"] = cid if ids else None
            r[m] = float(works.loc[cid]) if ids else 0.0
        order = str(pk.order.get(c["cell"], "")).split()
        r["shown_at"] = order.index(r["P3_id"]) + 1 if not r["P3_fallback"] and r["P3_id"] in order else None
        rows.append(r)
    return pd.DataFrame(rows)


def diff(T: pd.DataFrame, a: str, b: str) -> dict:
    """칸마다 a − b, 쌍 묶음 재표집 95% 구간."""
    d = T.assign(d=T[a] - T[b])
    lo, hi = np.percentile(reps_cluster(d, "d", np.random.default_rng(SEED)), [2.5, 97.5])
    return dict(est=float(d.d.mean()), lo=float(lo), hi=float(hi), cells=len(d), pairs=int(d.pair_id.nunique()))


def analyse(T: pd.DataFrame, text: pd.Series, funny: pd.Series, flag: pd.Series | None = None) -> dict:
    main = diff(T, "P3", "pool")
    res = dict(main=dict(main, passed=bool(main["lo"] > 0)),
               secondary={"P2-pool": diff(T, "P2", "pool"), "P3-P2": diff(T, "P3", "P2")},
               rates=dict(pool=float(T["pool"].mean()), best=None, **{m: float(T[m].mean()) for m in METHODS}),
               by_format={k: diff(g, "P3", "pool") for k, g in T.groupby("format")},
               by_stratum={k: diff(g, "P3", "pool") for k, g in T.groupby("stratum")},
               listener_by_format={k: diff(g, "P2", "pool") for k, g in T.groupby("format")}, methods={})
    for m in METHODS:
        ids = T[f"{m}_id"].dropna()
        x = text.reindex(ids).dropna()
        res["methods"][m] = dict(n=len(ids), template_rate=template_rate(x.tolist()), distinct2=distinct2(x.tolist()),
                                 funny=float(funny.reindex(ids).mean()),
                                 overlap=None if flag is None else float(flag.reindex(ids).astype(float).mean()))
    res["shown_at"] = {int(k): int(v) for k, v in T.shown_at.dropna().value_counts().sort_index().items()}
    res["counts"] = dict(cells=len(T), candidates=int(T.n_cand.sum()), empty_cells=int((T.n_cand == 0).sum()),
                         underfilled=int((T.n_cand < 10).sum()), unparsed_judgements=int(T.unparsed.sum()),
                         **{f"{m}_fallback": int(T[f"{m}_fallback"].sum()) for m in METHODS})
    return res


def table(res: dict, title: str) -> str:
    f = lambda v: f"{v['est']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]"
    g = lambda v: "—" if v is None or np.isnan(v) else f"{v:.3f}"
    m, c = res["main"], res["counts"]
    L = [f"# {title}", "", "성립 = phi-4 works_pair yes. [ ]는 쌍 묶음 재표집 95% 구간.", "",
         f"**주 비교** 생성 모델 선택 − 후보 평균: {f(m)} ({m['cells']}칸, {m['pairs']}쌍) → **{'통과' if m['passed'] else '탈락'}**", "",
         "| 방법 | 성립 | 후보 평균과의 차이 | template rate | distinct-2 | 웃김 | overlap rate |", "|---|---|---|---|---|---|---|",
         f"| 후보 평균 | {res['rates']['pool']:.3f} | | | | | |"]
    d = dict(P1="", P2=f(res["secondary"]["P2-pool"]), P3=f(m))
    for k, name in METHODS.items():
        v = res["methods"][k]
        L.append(f"| {name} | {res['rates'][k]:.3f} | {d[k]} | {g(v['template_rate'])} | {g(v['distinct2'])} | {g(v['funny'])} | {g(v['overlap'])} |")
    L += ["", f"생성 모델 선택 − 청자 모델 선택: {f(res['secondary']['P3-P2'])}", "", "| 나눈 기준 | 생성 모델 선택 − 후보 평균 | 칸 |", "|---|---|---|"]
    L += [f"| {k} | {f(v)} | {v['cells']} |" for part in ("by_format", "by_stratum") for k, v in res[part].items()]
    L += ["", f"보여 준 자리별 고른 횟수: {res['shown_at']}", "",
          f"칸 {c['cells']}개, 후보 {c['candidates']}개. 후보 없는 칸 {c['empty_cells']}, 10개를 못 채운 칸 {c['underfilled']}, "
          f"판정 답을 못 읽은 문장 {c['unparsed_judgements']}, 고르기 답이 없어 무작위로 바꾼 칸: 생성 모델 {c['P3_fallback']}, "
          f"청자 모델 {c['P2_fallback']}"]
    return "\n".join(L) + "\n"


def run(stage: str, gen: str, model: str, judge_tag: str, limit: int | None = None) -> tuple[pd.DataFrame, dict]:
    gdir = stage_dir(stage) / gen
    adir = gdir / f"A_{model}"
    cand = pd.read_csv(gdir / "candidates.csv")
    items = pd.read_csv(adir / f"judge2_{judge_tag}" / "items.csv")
    T = cell_table(stage, cells_v2(stage)[:limit], cand, set(pd.read_csv(gdir / "cells.csv").cell), pd.read_csv(gdir / "picks.csv"),
                   pd.read_csv(adir / "selections.csv"), items)
    nov = adir / "novelty_olmo.csv"
    flag = pd.read_csv(nov).set_index("cand_id").flag if nov.exists() else None
    res = analyse(T, cand.set_index("cand_id").text, items.set_index("cand_id").funny.astype(float), flag)
    P = cand[cand.source == "P"].assign(w=lambda d: d.cand_id.map(items.set_index("cand_id").works.map(to01)).fillna(0.0))
    best = P.groupby("cell").w.max().reindex(T.cell).fillna(0.0)
    res["rates"]["best"] = float(best.mean())  # 칸마다 성립 후보가 하나라도 있는 비율
    return T, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="e13", choices=["e13", "main"])
    ap.add_argument("--gen", default="olmo-2-0325-32b-instruct-4bit")
    ap.add_argument("--model", default="pythia-1.4b")
    ap.add_argument("--judge-tag", default="phi-4-4bit")
    ap.add_argument("--limit", type=int, default=None, help="시험용: 앞의 칸 몇 개만")
    a = ap.parse_args()
    try:
        T, res = run(a.stage, a.gen, a.model, a.judge_tag, a.limit)
    except ValueError as e:
        sys.exit(f"아직 분석할 수 없다. {e}")
    except FileNotFoundError as e:
        sys.exit(f"아직 분석할 수 없다. 앞 단계의 파일이 없다: {e.filename}")
    tab = table(res, "E13 생성 모델 선택 확인" if a.stage == "e13" else "본 실행 자료로 다시 낸 값 (E13 설계 0절, 탐색)")
    print(tab)
    if a.stage != "e13":
        return
    out = stage_dir(a.stage) / a.gen / f"A_{a.model}" / ("report" + (f"-limit{a.limit}" if a.limit else ""))
    write_config(out, dict(stage=a.stage, gen=a.gen, model=a.model, judge_tag=a.judge_tag, limit=a.limit, design="docs/E13_DESIGN.md"))
    T.to_csv(out / "cells.csv", index=False)
    dump(out / "metrics.json", res)
    (out / "table.md").write_text(tab, encoding="utf-8")


if __name__ == "__main__":
    main()
