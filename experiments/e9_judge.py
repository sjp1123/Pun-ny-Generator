"""E9 판정기 검증 (docs/E9_DESIGN.md): GPU(20GB)에 들어가는 가장 큰 오픈 판정기의 P(yes)가 연구자 판단과 맞는지 연구자의 기존 평가로 잰다.

  inputs   판정할 문장 표 → e9/judge_items.csv, A/B 문항 표 → e9/ab_pairs.csv
           E5: e6/judge_inputs.csv 중 연구자가 평가한 문장(칸 평가지와 B0). 개발/확인 나눔은 e6/judge_split.json 그대로
           A/B: E6 1·2회차, E7 파일럿 B, E8 파일럿의 평가지와 열쇠. 문장은 평가지에 보인 그대로, w_p 표기는 후보 파일의 pun_word
  judge    [GPU] 판정기 하나와 질문 하나로 문장마다 P(yes)를 낸다(답 첫 토큰의 yes/no 확률, 온도 0)
           → results/e9/judge_<판정기>_<질문>/ scores.csv, calls.jsonl, config.json
  dev      E5 개발 절반에서 후보 4개(판정기 2 × 질문 2) 중 하나를 고르고 P(yes) 문턱을 정한다 → results/e9/dev/
  confirm  고른 조합을 A/B 238문항(주 기준)과 E5 확인 절반(보조 기준)에서 한 번 잰다 → results/e9/confirm/

사용 (GPU PC, Ollama):
  python -X utf8 experiments/e9_judge.py judge --backend ollama --judge gemma3:27b --q c0
  python -X utf8 experiments/e9_judge.py judge --backend ollama --judge qwen3:32b --think false --q c1
  python -X utf8 experiments/e9_judge.py judge --backend hf --judge microsoft/phi-4 --q c0        (기준선, NF4)
  (CPU 시험) judge --backend ollama --judge qwen3.5:4b --think false --q c0 --limit 5
원래 PC: python -X utf8 experiments/e9_judge.py inputs | dev | confirm
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

from data import RESULTS
from e5 import stable_seed, write_config
from e6_scorer import INPUTS as E6_INPUTS, bal_acc, judgeable, kappa, labels, prompt_sha, render
from rules import dump

ROOT = Path(__file__).resolve().parents[1]
E9_DIR = ROOT / "e9"
ITEMS, PAIRS = E9_DIR / "judge_items.csv", E9_DIR / "ab_pairs.csv"
OUT = RESULTS / "e9"
QUESTIONS = ("c0", "c1")
JUDGES = ("gemma3-27b", "qwen3-32b")  # 후보(실행 전 고정). tag_of("gemma3:27b"), tag_of("qwen3:32b")
BASE = ("phi-4-4bit", "c0")  # 기준선: phi-4 NF4 works_pair
AB_MIN, AUC_MIN, HEAD_MIN = 0.65, 0.70, 0.5  # HEAD: 칸마다 1위 고르기가 무작위→최선 사이 여지의 몇 할을 얻는가
B_BOOT, SEED = 5000, 20261112
AB_ROUNDS = {  # 회차: 평가지 폴더, 열쇠의 새 방법·기준 열, 새 방법이 A인지 적힌 열, 후보 폴더 (모두 RESULTS 아래)
    "e6r1": dict(ab="e6/pilot/ab/olmo-2-0325-32b-instruct-4bit", new="cand_v3", base="cand_v2", side="v3_side", new_name="v3",
                 cands=["e6/pilot/v2/olmo-2-0325-32b-instruct-4bit", "e6/pilot/v3/olmo-2-0325-32b-instruct-4bit"]),
    "e6r2": dict(ab="e6/pilot/ab/olmo-2-0325-32b-instruct-4bit-r2", new="cand_v3", base="cand_v2", side="v3_side", new_name="v3",
                 cands=["e6/pilot/v2/olmo-2-0325-32b-instruct-4bit-r2", "e6/pilot/v3/olmo-2-0325-32b-instruct-4bit-r2"]),
    "e7b": dict(ab="e7/pilot/ab/olmo-2-0325-32b-instruct-4bit", new="cand_v4", base="cand_v2", side="v4_side", new_name="v4",
                cands=[f"e7/{sp}/{m}/olmo-2-0325-32b-instruct-4bit" for sp in ("pilot", "pilot_extra") for m in ("v2", "v4")]),
    "e8": dict(ab="e8/pilot/ab", new="cand_new", base="cand_base", side="new_side", new_name="qwen2.5-32b",
               cands=["e8/pilot/olmo-2-0325-32b-instruct-4bit", "e8/pilot/qwen2.5-32b-instruct-4bit-dq"]),
}


# ---------------------------------------------------------------- 판정할 문장
def norm_choice(v) -> str:
    return str(v).strip().upper().replace("＝", "=")


def ab_rows(rnd: str, cfg: dict, S: pd.DataFrame, K: pd.DataFrame, C: pd.DataFrame) -> tuple[list, list]:
    """한 회차의 평가지(S), 열쇠(K), 후보(C) → 판정할 문장 행과 A/B 문항 행. 평가지 문장과 후보 문장이 다르면 멈춘다."""
    if not C.cand_id.is_unique:
        raise ValueError(f"{rnd}: 후보 id가 겹친다")
    C = C.set_index("cand_id")
    items, pairs = [], []
    for r in S.merge(K, left_on="번호", right_on="no").to_dict("records"):
        new, base, side = r[cfg["new"]], r[cfg["base"]], norm_choice(r[cfg["side"]])
        ca, cb = (new, base) if side == "A" else (base, new)
        for cand, shown, lab in ((ca, r["A"], "A"), (cb, r["B"], "B")):
            c = C.loc[cand]
            if str(c.text).strip() != str(shown).strip():
                raise ValueError(f"{rnd} {r['no']}{lab}: 평가지 문장과 후보 문장이 다르다 ({cand})")
            wp = c.pun_word if isinstance(c.pun_word, str) and c.pun_word.strip() else c.w_p
            items.append(dict(item_id=f"ab:{rnd}:{cand}", set="ab", source="new" if cand == new else "base", cell=r["cell"],
                              pair_id=r["pair_id"], text=str(shown).strip(), w_p=wp, w_a=c.w_a, g_p=r["w_p 뜻"], g_a=r["w_a 뜻"]))
        pairs.append(dict(round=rnd, no=int(r["no"]), cell=r["cell"], pair_id=r["pair_id"], format=r.get("format"),
                          item_a=f"ab:{rnd}:{ca}", item_b=f"ab:{rnd}:{cb}", choice=norm_choice(r["답"]), new_side=side,
                          new_name=cfg["new_name"]))
    return items, pairs


def inputs():
    L = labels()
    I = pd.read_csv(E6_INPUTS)
    E = I[I.cand_id.isin(set(L.cand_id))].rename(columns={"cand_id": "item_id"}).assign(set="e5")
    miss = set(L.cand_id) - set(E.item_id)
    if miss:
        raise SystemExit(f"E5 평가 문장 중 판정 입력에 없는 것: {sorted(miss)[:5]} … {len(miss)}개")
    items, pairs = [], []
    for rnd, cfg in AB_ROUNDS.items():
        d = RESULTS / cfg["ab"]
        S = pd.read_csv(d / "ab_sheet.csv", encoding="utf-8-sig")
        K = pd.read_csv(d / "ab_key.csv")
        C = pd.concat([pd.read_csv(RESULTS / f / "candidates.csv") for f in cfg["cands"]], ignore_index=True)
        it, pr = ab_rows(rnd, cfg, S, K, C)
        items += it
        pairs += pr
        print(f"{rnd}: 문항 {len(pr)}, 답 {pd.Series([p['choice'] for p in pr]).value_counts().to_dict()}")
    cols = ["item_id", "set", "source", "cell", "pair_id", "text", "w_p", "w_a", "g_p", "g_a"]
    T = pd.concat([E[cols], pd.DataFrame(items)[cols]], ignore_index=True)
    if not T.item_id.is_unique:
        raise SystemExit("판정 문장 id가 겹친다")
    E9_DIR.mkdir(exist_ok=True)
    T.to_csv(ITEMS, index=False)
    pd.DataFrame(pairs).to_csv(PAIRS, index=False)
    print(f"판정할 문장 {len(T)}개 {T.set.value_counts().to_dict()} → {ITEMS}\nA/B 문항 {len(pairs)}개 → {PAIRS}")


# ---------------------------------------------------------------- 판정
def judge_tag(a) -> str:
    from e5_gen import tag_of
    return (tag_of(a.judge) + ("-4bit" if a.backend == "hf" and not a.no_4bit else "") + ("-dq" if a.double_quant else "")
            + (f"-limit{a.limit}" if a.limit else ""))


def judge(a):
    from e5_gen import Generator
    from e5_generate import Log
    T = pd.read_csv(ITEMS)
    if a.limit:
        T = T.groupby("set").head(a.limit)
    out = OUT / f"judge_{judge_tag(a)}_{a.q}"
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out / "calls.jsonl", key="call_id")
    gen, rows, t0, n_new = None, [], time.time(), 0
    for i, r in enumerate(T.itertuples(), 1):
        cid = f"{a.q}|{r.item_id}"
        rec = log.rec.get(cid)
        if rec is None and judgeable(r):
            gen = gen or Generator(a.backend, a.judge, a.device, think=None if a.think is None else a.think == "true",
                                   load_4bit=a.backend == "hf" and not a.no_4bit, double_quant=a.double_quant)
            rec = dict(call_id=cid, **gen.yes_prob(render(a.q, r)))
            log.add(rec)
            n_new += 1
        rows.append(dict(item_id=r.item_id, set=r.set, p_yes=rec["p_yes"] if rec else np.nan,
                         mass=rec["mass"] if rec else np.nan, top=rec["top"] if rec else None))
        if i % 50 == 0:
            el = (time.time() - t0) / 60
            print(f"  {i}/{len(T)}  새로 {n_new}  {el:.1f}분" + (f" (남은 약 {el / n_new * (len(T) - i):.0f}분)" if n_new else ""), flush=True)
    S = pd.DataFrame(rows)
    S.to_csv(out / "scores.csv", index=False)
    print(f"{out.name}: 문장 {len(S)}, P(yes) 없음 {int(S.p_yes.isna().sum())}, 평균 P(yes) {S.p_yes.mean():.3f}, "
          f"yes/no 확률 합 중앙값 {S.mass.median():.3f}, {(time.time() - t0) / 60:.1f}분", flush=True)
    if gen is None and (out / "config.json").exists():  # 모두 기록에서 읽은 재실행이면 처음 실행의 기록을 둔다
        return
    info = gen.info if gen is not None else dict(backend=a.backend, model=a.judge, note="모두 기록에서 읽음")
    write_config(out, dict(judge=info, q=a.q, prompt_sha256=prompt_sha()[a.q], scoring="첫 토큰 상위 20개의 yes/no 확률 정규화",
                           items=ITEMS.relative_to(ROOT).as_posix(), n_items=len(T), limit=a.limit))


# ---------------------------------------------------------------- 지표
def scores(judge: str, q: str) -> pd.Series | None:
    f = OUT / f"judge_{judge}_{q}" / "scores.csv"
    return pd.read_csv(f).set_index("item_id").p_yes if f.exists() else None


def cell_auc_parts(P: pd.DataFrame) -> pd.DataFrame:
    """칸 안 (성립, 실패) 문장 짝마다 점수 순서가 맞는지: 쌍(pair_id)마다 맞은 수와 짝 수. 같은 점수는 0.5, 점수 없음은 짝에서 뺀다."""
    out = []
    for (pid, _), g in P.groupby(["pair_id", "cell"]):
        p = g[g.h_c == 1].s.to_numpy(float)
        n = g[g.h_c == 0].s.to_numpy(float)
        p, n = p[~np.isnan(p)], n[~np.isnan(n)]
        if len(p) and len(n):
            out.append(dict(pair_id=pid, win=float((p[:, None] > n[None, :]).sum() + 0.5 * (p[:, None] == n[None, :]).sum()),
                            tot=float(len(p) * len(n))))
    return pd.DataFrame(out, columns=["pair_id", "win", "tot"]).groupby("pair_id")[["win", "tot"]].sum()


def pick_cells(P: pd.DataFrame) -> pd.DataFrame:
    """칸마다 점수 1위 문장(같으면 e6 pick_sim과 같은 고정 순서)의 연구자 (c). 점수 없는 문장은 맨 뒤."""
    P = P.assign(s0=P.s.fillna(-np.inf), tie=P.cand_id.map(lambda c: stable_seed("e6", "pick", c) / 2**32))
    top = P.sort_values(["s0", "tie"], ascending=False).groupby("cell").head(1).set_index("cell")
    g = P.groupby("cell")
    return pd.DataFrame(dict(pair_id=g.pair_id.first(), pick=top.h_c, random=g.h_c.mean(), best=g.h_c.max()))


def best_threshold(x: pd.Series, y: pd.Series) -> float:
    """P(yes) ≥ t를 성립으로 볼 때 균형 정확도가 가장 높은 t. 같으면 0.5에 가까운 것."""
    v = np.sort(x.dropna().unique())
    cands = np.unique(np.concatenate([[0.0, 1.0 + 1e-9], (v[1:] + v[:-1]) / 2 if len(v) > 1 else v]))
    sc = [(bal_acc((x >= t).astype(float).where(x.notna(), 0.0), y), -abs(t - 0.5), t) for t in cands]
    return float(max(sc, key=lambda z: (np.nan_to_num(z[0], nan=-1), z[1]))[2])


def boot_ratio(num: np.ndarray, den: np.ndarray) -> list:
    """묶음(쌍)마다의 분자·분모를 다시 뽑아 비율의 95% 구간."""
    if not len(num):
        return [np.nan, np.nan]
    idx = np.random.default_rng(SEED).integers(0, len(num), (B_BOOT, len(num)))
    d = den[idx].sum(1)
    r = np.where(d > 0, num[idx].sum(1) / np.where(d > 0, d, 1), np.nan)
    return [float(x) for x in np.nanpercentile(r, [2.5, 97.5])]


def e5_metrics(Lh: pd.DataFrame, s: pd.Series, t: float | None = None) -> dict:
    """E5 평가 문장(한 절반)에서: 칸 안 AUC(P), 칸마다 1위 모의 성립(P), 문턱 t에서 균형 정확도·κ(P와 B1)."""
    P = Lh[Lh.source == "P"].drop_duplicates(["cell", "cand_id"]).assign(s=lambda d: d.cand_id.map(s))
    pb = Lh[Lh.source.isin(["P", "B1"])].drop_duplicates(["cell", "cand_id"])
    x = pb.cand_id.map(s)
    t = best_threshold(x, pb.h_c) if t is None else t
    pred = (x >= t).astype(float).where(x.notna(), 0.0)
    ca, pk = cell_auc_parts(P), pick_cells(P)
    pc = pk.groupby("pair_id").pick.agg(["sum", "count"])
    return dict(n_p=len(P), n_pb=len(pb), missing=int(x.isna().sum()), threshold=t,
                cell_auc=float(ca.win.sum() / ca.tot.sum()) if ca.tot.sum() else np.nan, cell_pairs=int(ca.tot.sum()),
                cell_auc_ci=boot_ratio(ca.win.to_numpy(), ca.tot.to_numpy()),
                pick=float(pk.pick.mean()), pick_ci=boot_ratio(pc["sum"].to_numpy(float), pc["count"].to_numpy(float)),
                pick_random=float(pk.random.mean()), pick_best=float(pk.best.mean()), cells=len(pk),
                headroom=float((pk.pick.mean() - pk.random.mean()) / (pk.best.mean() - pk.random.mean()))
                if pk.best.mean() > pk.random.mean() else np.nan,
                bal_acc=bal_acc(pred, pb.h_c), kappa=kappa(pred, pb.h_c), yes=float(pred.mean()), human_yes=float(pb.h_c.mean()),
                yes_when_a_no=float(pred[pb.h_a.to_numpy() == 0].mean()) if (pb.h_a == 0).any() else np.nan)


def ab_agree(Pairs: pd.DataFrame, s: pd.Series) -> pd.DataFrame:
    """답이 갈린 A/B 문항마다: 연구자가 고른 쪽의 점수가 높으면 1, 같거나 점수가 없으면 0.5, 낮으면 0."""
    D = Pairs[Pairs.choice.isin(["A", "B"])].copy()
    sa, sb = D.item_a.map(s), D.item_b.map(s)
    diff = (sa - sb).where(D.choice == "A", sb - sa)
    D["agree"] = np.where(diff.isna(), 0.5, np.where(diff > 0, 1.0, np.where(diff < 0, 0.0, 0.5)))
    return D


def ab_summary(Pairs: pd.DataFrame, s: pd.Series) -> dict:
    D = ab_agree(Pairs, s)
    g = D.assign(cl=D["round"] + ":" + D.pair_id.astype(str)).groupby("cl").agree.agg(["sum", "count"])
    return dict(n=len(D), agree=float(D.agree.mean()), ci=boot_ratio(g["sum"].to_numpy(float), g["count"].to_numpy(float)),
                ties=int((D.agree == 0.5).sum()), by_round=D.groupby("round").agree.mean().round(4).to_dict())


def fmt(v, d=3):
    return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"


# ---------------------------------------------------------------- 개발 / 확인
def dev(a):
    L = labels()
    D = L[L.half == "dev"]
    od = OUT / "dev"
    combos = [(j, q) for j in JUDGES for q in QUESTIONS]
    have = {k: scores(*k) for k in combos + [BASE]}
    missing = [f"{j}:{q}" for (j, q), s in have.items() if s is None]
    if missing:
        raise SystemExit(f"판정 결과가 없다: {missing}. 후보 4개와 기준선이 모두 있어야 고른다.")
    res = {f"{j}:{q}": e5_metrics(D, have[(j, q)]) for j, q in combos + [BASE]}
    num = lambda v: -1.0 if v is None or np.isnan(v) else float(v)
    best = max((f"{j}:{q}" for j, q in combos), key=lambda k: (num(res[k]["cell_auc"]), num(res[k]["bal_acc"])))
    j, q = best.split(":")
    out = dict(half="dev", metrics=res, chosen=dict(judge=j, q=q, threshold=res[best]["threshold"]),
               base=dict(judge=BASE[0], q=BASE[1], threshold=res[f"{BASE[0]}:{BASE[1]}"]["threshold"]),
               rule="E5 개발 절반 P 문장의 칸 안 AUC가 가장 높은 것, 같으면 P·B1 균형 정확도")
    od.mkdir(parents=True, exist_ok=True)
    dump(od / "metrics.json", out)
    lines = [f"# E9 개발 절반 (P {res[best]['n_p']}문장, {res[best]['cells']}칸)", "",
             "| 조합 | 칸 안 AUC [95%] | 1위 모의 성립 | 문턱 | 균형 정확도 | κ | (a) 아니오에 yes | 점수 없음 |", "|---|---|---|---|---|---|---|---|"]
    for k, v in res.items():
        lines.append(f"| {k}{' (기준선)' if k == f'{BASE[0]}:{BASE[1]}' else ''} | {fmt(v['cell_auc'])} [{fmt(v['cell_auc_ci'][0])}, "
                     f"{fmt(v['cell_auc_ci'][1])}] | {fmt(v['pick'])} | {fmt(v['threshold'], 2)} | {fmt(v['bal_acc'])} | {fmt(v['kappa'])} | "
                     f"{fmt(v['yes_when_a_no'], 2)} | {v['missing']} |")
    v = res[best]
    lines += ["", f"무작위 1개 {fmt(v['pick_random'])}, 칸마다 최선 {fmt(v['pick_best'])}", "", f"고름: {best}, 문턱 {fmt(v['threshold'], 3)}"]
    (od / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_config(od, dict(judges=JUDGES, questions=QUESTIONS, base=BASE, split="e6/judge_split.json"))
    print("\n".join(lines))


def confirm(a):
    ch = json.loads((OUT / "dev" / "metrics.json").read_text(encoding="utf-8"))
    oc = OUT / "confirm"
    if (oc / "metrics.json").exists() and not a.force:
        raise SystemExit(f"이미 쟀다: {oc}. 확인은 한 번만 잰다.")
    c, b = ch["chosen"], ch["base"]
    s, sb = scores(c["judge"], c["q"]), scores(b["judge"], b["q"])
    L = labels()
    C = L[L.half == "confirm"]
    Pairs = pd.read_csv(PAIRS)
    ab, ab_b = ab_summary(Pairs, s), ab_summary(Pairs, sb)
    e5, e5_b = e5_metrics(C, s, c["threshold"]), e5_metrics(C, sb, b["threshold"])
    crit = dict(ab_min=ab["agree"] >= AB_MIN, ab_over_phi4=ab["agree"] > ab_b["agree"],
                cell_auc_min=e5["cell_auc"] >= AUC_MIN, pick_headroom=e5["headroom"] >= HEAD_MIN)
    others = {f"{j}:{q}": ab_summary(Pairs, scores(j, q))["agree"] for j in JUDGES for q in QUESTIONS
              if (j, q) != (c["judge"], c["q"]) and scores(j, q) is not None}
    res = dict(chosen=c, ab=ab, ab_base=ab_b, e5_confirm=e5, e5_confirm_base=e5_b, criteria=crit, passed=all(crit.values()),
               explore_other_combos_ab=others, thresholds=dict(ab_min=AB_MIN, cell_auc_min=AUC_MIN, headroom_min=HEAD_MIN))
    oc.mkdir(parents=True, exist_ok=True)
    dump(oc / "metrics.json", res)
    lines = [f"# E9 확인: {c['judge']}:{c['q']} — {'통과' if res['passed'] else '실패'}", "",
             "| 기준 | 판정기 | phi-4 기준선 | 기준 | 넘음 |", "|---|---|---|---|---|",
             f"| A/B 일치 ({ab['n']}문항) | {fmt(ab['agree'])} [{fmt(ab['ci'][0])}, {fmt(ab['ci'][1])}] | {fmt(ab_b['agree'])} | "
             f"≥ {AB_MIN}, phi-4보다 높음 | {crit['ab_min'] and crit['ab_over_phi4']} |",
             f"| E5 확인 칸 안 AUC | {fmt(e5['cell_auc'])} [{fmt(e5['cell_auc_ci'][0])}, {fmt(e5['cell_auc_ci'][1])}] | {fmt(e5_b['cell_auc'])} | "
             f"≥ {AUC_MIN} | {crit['cell_auc_min']} |",
             f"| E5 확인 1위 모의 성립 | {fmt(e5['pick'])} [{fmt(e5['pick_ci'][0])}, {fmt(e5['pick_ci'][1])}] | {fmt(e5_b['pick'])} | "
             f"여지의 {HEAD_MIN} 이상 (무작위 {fmt(e5['pick_random'])}, 최선 {fmt(e5['pick_best'])}, 얻은 몫 {fmt(e5['headroom'])}) | "
             f"{crit['pick_headroom']} |", "",
             f"회차별 A/B 일치: {ab['by_round']}", f"(탐색) 고르지 않은 조합의 A/B 일치: {others}",
             f"문턱 {fmt(c['threshold'], 3)}에서 E5 확인 P·B1 균형 정확도 {fmt(e5['bal_acc'])}, κ {fmt(e5['kappa'])}"]
    (oc / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_config(oc, dict(chosen=c, base=b))
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["inputs", "judge", "dev", "confirm"])
    ap.add_argument("--backend", default="ollama", choices=["hf", "ollama"])
    ap.add_argument("--judge", default=None, help="Ollama 모델 이름(gemma3:27b) 또는 HF 이름(microsoft/phi-4)")
    ap.add_argument("--q", default="c0", choices=list(QUESTIONS))
    ap.add_argument("--no-4bit", action="store_true", help="hf에서 NF4를 끈다")
    ap.add_argument("--double-quant", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--think", default=None, choices=["true", "false"])
    ap.add_argument("--limit", type=int, default=None, help="시험용: 묶음(e5/ab)마다 앞의 몇 문장만 (폴더에 -limitN)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.cmd == "judge" and not a.judge:
        ap.error("judge에는 --judge가 필요하다")
    {"inputs": inputs, "judge": lambda: judge(a), "dev": lambda: dev(a), "confirm": lambda: confirm(a)}[a.cmd]()


if __name__ == "__main__":
    main()
