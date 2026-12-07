"""E6 파일럿 판단 (docs/E6_DESIGN.md 4절): v2와 v3를 연구자가 블라인드 A/B로 비교한다. phi-4 성립은 보조로 함께 본다.

  sheet  칸마다 v2 후보 2개와 v3 후보 2개를 고정 시드로 뽑아 짝지은다(20칸 × 2 = 40문항). A/B 중 어느 쪽이 v3인지는 문항마다 무작위.
         → results/e6/pilot/ab/<생성기>/ab_sheet.csv (엑셀에서 열림), ab_key.csv (평가가 끝나기 전에는 열지 않는다), ab_guide.txt
  score  '답' 열(A / B / =)을 읽어 v3를 고른 비율(= 제외)과 양측 이항 검정, 형식별 값 → ab_result.json
         판정 규칙(실행 전에 고정): v3 비율 ≥ 0.60이면 v3를 E6 본 실행에 쓴다. 못 미치면 고쳐서 다시(파일럿은 최대 3회)
  judge  [GPU] phi-4(NF4) works_pair를 두 방식의 모든 후보에 묻는다(보조) → results/e6/pilot/judge_<판정기>/answers.csv, calls.jsonl
  phi    judge 결과 요약: 방식별 성립과 칸별 차이(v3 − v2), 쌍 묶음 재표집 95% 구간 → results/e6/pilot/judge_<판정기>/summary.json

사용: python -X utf8 experiments/e6_pilot.py sheet            (2회차는 모든 명령에 --round 2)
      python -X utf8 experiments/e6_pilot.py judge          (GPU)
      python -X utf8 experiments/e6_pilot.py score
      python -X utf8 experiments/e6_pilot.py phi
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

from data import RESULTS
from e5 import stable_seed, write_config
from rules import dump

ROOT = Path(__file__).resolve().parents[1]
PILOT = RESULTS / "e6" / "pilot"
SAMPLES = ROOT / "e6" / "samples.json"
WORKS_PAIR = ROOT / "e5" / "judge_val" / "prompts" / "works_pair.txt"
PER_CELL, SHARE_MIN, B_BOOT, SEED = 2, 0.60, 5000, 20261112
GUIDE = """E6 파일럿 A/B 평가 방법
- 문항마다 같은 쌍으로 만든 문장 두 개(A, B)가 있다. 두 문장은 서로 다른 생성 방식에서 나왔고, 어느 쪽이 어느 방식인지는 알려 주지 않는다.
- '말장난 단어 → 숨은 단어'와 두 단어의 뜻을 보고, 더 나은 말장난을 고른다.
  기준: 두 뜻이 모두 문장에서 자연스럽게 서는가, 문장이 자연스러운가, 더 웃긴가 (이 순서로 무게를 둔다). E5 S4 A/B와 같다.
- '답' 열에 A, B, 또는 = (비슷함)을 적는다. '근거' 열은 짧게 써도 되고 비워도 된다.
- ab_key.csv와 results/e6/pilot/의 다른 파일(후보 목록, 판정 결과)은 평가가 다 끝나기 전에는 열지 않는다.
- 엑셀에서 열고 같은 이름(CSV UTF-8)으로 저장한다.
"""


def rsuf(a) -> str:
    return "" if a.round == 1 else f"-r{a.round}"


def pairs() -> dict:
    return {p["pair_id"]: p for p in json.loads(SAMPLES.read_text(encoding="utf-8"))["pilot"]}


def load(method: str, gen: str) -> pd.DataFrame:
    return pd.read_csv(PILOT / method / gen / "candidates.csv")


def sheet(a):
    V2, V3 = load("v2", a.gen), load("v3", a.gen)
    rng = np.random.default_rng(stable_seed("e6", "pilot_ab", *(() if a.round == 1 else (f"r{a.round}",))))
    gl = pairs()
    rows, key, n = [], [], 0
    cells_ = sorted(set(V2.cell) | set(V3.cell))
    cells_ = [cells_[i] for i in rng.permutation(len(cells_))]
    for cell in cells_:
        x2, x3 = V2[V2.cell == cell], V3[V3.cell == cell]
        m = min(PER_CELL, len(x2), len(x3))
        if m == 0:
            print(f"건너뜀: {cell} 후보 v2 {len(x2)}, v3 {len(x3)}")
            continue
        s2 = x2.iloc[rng.choice(len(x2), m, replace=False)]
        s3 = x3.iloc[rng.choice(len(x3), m, replace=False)]
        for r2, r3 in zip(s2.itertuples(), s3.itertuples()):
            n += 1
            v3_is_a = bool(rng.integers(2))
            A, B = (r3, r2) if v3_is_a else (r2, r3)
            g = gl.get(r2.pair_id, {})
            rows.append({"번호": n, "쌍": f"{r2.w_p} → {r2.w_a}", "w_p 뜻": g.get("gloss_p", ""), "w_a 뜻": g.get("gloss_a", ""),
                         "A": A.text, "B": B.text, "답": "", "근거": ""})
            key.append(dict(no=n, cell=cell, format=r2.format, pair_id=r2.pair_id, cand_v2=r2.cand_id, cand_v3=r3.cand_id,
                            v3_side="A" if v3_is_a else "B"))
    out = PILOT / "ab" / a.gen
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "ab_sheet.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(key).to_csv(out / "ab_key.csv", index=False)
    (out / "ab_guide.txt").write_text(GUIDE, encoding="utf-8")
    print(f"평가지 {len(rows)}문항 → {out / 'ab_sheet.csv'}")


def score(a):
    from scipy.stats import binomtest
    out = PILOT / "ab" / a.gen
    S = pd.read_csv(out / "ab_sheet.csv", encoding="utf-8-sig")
    K = pd.read_csv(out / "ab_key.csv")
    D = S.merge(K, left_on="번호", right_on="no")
    ans = D["답"].astype(str).str.strip().str.upper().replace({"＝": "=", "NAN": ""})
    bad = D[~ans.isin(["A", "B", "="])]
    if len(bad):
        raise SystemExit(f"답이 A, B, = 가 아닌 문항: {bad['번호'].tolist()}")
    D["decided"], D["v3_win"] = ans != "=", ans == D.v3_side

    def summ(d):
        k, n = int((d.v3_win & d.decided).sum()), int(d.decided.sum())
        return dict(n=len(d), ties=int((~d.decided).sum()), decided=n, v3=k, v2=n - k, share_v3=k / n if n else None,
                    p_two_sided=float(binomtest(k, n, 0.5).pvalue) if n else None)

    res = dict(all=summ(D), by_format={f: summ(g) for f, g in D.groupby("format")}, share_min=SHARE_MIN)
    res["use_v3"] = bool(res["all"]["share_v3"] is not None and res["all"]["share_v3"] >= SHARE_MIN)
    dump(out / "ab_result.json", res)
    print(json.dumps(res, ensure_ascii=False, indent=1))


def judge(a):
    from e5_gen import Generator, tag_of
    from judge_validate import Judge, yes_no
    T = pd.concat([load("v2", a.gen), load("v3", a.gen)], ignore_index=True)
    tag = tag_of(a.judge) + ("" if a.no_4bit else "-4bit")
    out = PILOT / f"judge_{tag}{rsuf(a)}"
    out.mkdir(parents=True, exist_ok=True)
    tmpl = WORKS_PAIR.read_text(encoding="utf-8").replace("\r\n", "\n").rstrip("\n")
    J = Judge(lambda: Generator(a.backend, a.judge, a.device, load_4bit=not a.no_4bit), out / "calls.jsonl")
    rows = []
    for r in T.itertuples():
        wp = r.pun_word if isinstance(r.pun_word, str) and r.pun_word.strip() else r.w_p
        p = re.sub(r"\{(\w+)\}", lambda m: str(dict(text=r.text, w_p=wp, w_a=r.w_a).get(m.group(1), m.group(0))), tmpl)
        rows.append(dict(cand_id=r.cand_id, method=r.method, cell=r.cell, pair_id=r.pair_id, works=yes_no(J.ask(f"works|{r.cand_id}", p))))
    pd.DataFrame(rows).to_csv(out / "answers.csv", index=False)
    info = J.gen.info if J.gen is not None else dict(model=a.judge, note="모두 기록에서 읽음")
    write_config(out, dict(judge=info, gen=a.gen, temperature=0.0, prompt="e5/judge_val/prompts/works_pair.txt", n=len(rows)))
    print(f"판정 {len(rows)}개 → {out}")


def phi(a):
    out = PILOT / f"judge_{a.judge_tag}{rsuf(a)}"
    A = pd.read_csv(out / "answers.csv")
    A["w"] = A.works.map(lambda v: 1.0 if str(v) == "True" else 0.0 if str(v) == "False" else np.nan).fillna(0.0)
    by_m = A.groupby("method").w.agg(["size", "mean"]).to_dict("index")
    C = A.groupby(["cell", "pair_id", "method"]).w.mean().unstack()
    d = (C["v3"] - C["v2"]).dropna().reset_index()
    g = d.groupby("pair_id")[0].agg(["sum", "count"])
    s, c = g["sum"].to_numpy(), g["count"].to_numpy()
    idx = np.random.default_rng(SEED).integers(0, len(g), (B_BOOT, len(g)))
    reps = s[idx].sum(1) / c[idx].sum(1)
    lo, hi = np.percentile(reps, [2.5, 97.5])
    res = dict(by_method=by_m, cell_diff_v3_minus_v2=dict(est=float(d[0].mean()), lo=float(lo), hi=float(hi), cells=len(d)))
    dump(out / "summary.json", res)
    print(json.dumps(res, ensure_ascii=False, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sheet", "score", "judge", "phi"])
    ap.add_argument("--gen", default="olmo-2-0325-32b-instruct-4bit")
    ap.add_argument("--backend", default="hf", choices=["hf", "ollama"])
    ap.add_argument("--judge", default="microsoft/phi-4")
    ap.add_argument("--judge-tag", default="phi-4-4bit")
    ap.add_argument("--no-4bit", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--round", type=int, default=1, help="파일럿 회차. 2 이상이면 생성기 폴더·평가지·판정 폴더 끝에 -r<회차>")
    a = ap.parse_args()
    a.gen = a.gen + rsuf(a)
    {"sheet": sheet, "score": score, "judge": judge, "phi": phi}[a.cmd](a)


if __name__ == "__main__":
    main()
