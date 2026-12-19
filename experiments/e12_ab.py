"""E12 블라인드 A/B (docs/E12_DESIGN.md 5절): 같은 칸의 v2 문장과 v5 문장을 연구자가 비교한다. 한 번만 한다.

  sheet   칸마다 v2 2개와 v5 2개를 고정 시드로 뽑아 짝짓고 섞는다(40칸이면 80문항) → results/e12/ab/ab_sheet.csv, ab_guide.txt,
          ab_key.csv(답을 고정할 때까지 커밋하지 않고 열지 않는다), ab_config.json(세 파일의 해시)
  freeze  받은 답을 확인하고 해시를 남긴다. 받은 파일을 읽으므로 python -I로 돌린다
  score   답이 갈린 문항에서 v5를 고른 비율과 쌍 묶음 재표집 95% 구간 → ab_result.json, table.md
          통과: 비율 ≥ 0.60이고 하한 > 0.5. 이 답은 판단에만 쓰고 결과 수치로 보고하지 않는다

사용: python -X utf8 experiments/e12_ab.py sheet
      python -I -X utf8 experiments/e12_ab.py freeze --sheet <받은 파일>
      python -X utf8 experiments/e12_ab.py score
"""
import argparse
import hashlib
import json
import shutil
import sys
from datetime import date, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

from e12 import AB_OUT
from e5 import stable_seed
from e9_judge import boot_ratio
from rules import dump

ROOT = Path(__file__).resolve().parents[1]
PER_CELL, SHARE_MIN, LOW_MIN = 2, 0.60, 0.5
ANSWERS = ("A", "B", "=")
GUIDE = """E12 A/B 평가 방법
- 문항마다 같은 단어 쌍으로 만든 한 줄 농담 두 개(A, B)가 있다. 두 문장은 서로 다른 생성 방식에서 나왔고, 어느 쪽이 어느 방식인지는 알려 주지 않는다.
- '쓰인 단어 → 숨은 단어'와 두 단어의 뜻을 보고 더 나은 말장난을 고른다.
  기준: 두 뜻이 모두 문장에서 서는가 → 문장이 자연스러운가 → 더 웃긴가 (이 순서로 무게를 둔다). 앞의 A/B와 같다.
- 문체로 어느 방식인지 짐작이 가더라도 문장만 보고 고른다.
- '답' 열에 A, B, 또는 = (비슷함)을 적는다. '근거' 열은 짧게 써도 되고 비워도 된다.
- ab_key.csv와 results/e12/ 안의 다른 파일(후보 목록, 점검 문장)은 평가가 다 끝나기 전에는 열지 않는다.
- 엑셀에서 열고 같은 이름(CSV UTF-8)으로 저장한다.
"""


def sha(f: Path) -> str:
    return hashlib.sha256(f.read_bytes()).hexdigest()


def build_sheet(V2: pd.DataFrame, V5: pd.DataFrame, gl: dict) -> tuple[list, list, list]:
    """칸마다 두 방식의 후보를 PER_CELL개씩 무작위로 뽑아 짝짓는다. 문항 순서와 A/B 자리도 무작위. → 평가지, 열쇠, 짝을 못 채운 칸"""
    rng = np.random.default_rng(stable_seed("e12", "ab"))
    Q, short = [], []
    for cell in sorted(f"{p}:oneliner" for p in gl):
        x2, x5 = (D[D.cell == cell].sort_values("cand_id") for D in (V2, V5))
        m = min(PER_CELL, len(x2), len(x5))
        if m < PER_CELL:
            short.append(dict(cell=cell, v2=len(x2), v5=len(x5)))
        s2, s5 = (x.iloc[rng.choice(len(x), m, replace=False)] if m else x.iloc[:0] for x in (x2, x5))
        for r2, r5 in zip(s2.itertuples(), s5.itertuples()):
            Q.append((cell, r2, r5, bool(rng.integers(2))))
    S, K = [], []
    for n, i in enumerate(rng.permutation(len(Q)), 1):
        cell, r2, r5, v5_is_a = Q[i]
        A, B = (r5, r2) if v5_is_a else (r2, r5)
        g = gl[r2.pair_id]
        S.append({"번호": n, "쌍": f"{g['w_p']} → {g['w_a']}", "w_p 뜻": g["gloss_p"], "w_a 뜻": g["gloss_a"], "A": A.text, "B": B.text, "답": "", "근거": ""})
        K.append(dict(no=n, cell=cell, pair_id=r2.pair_id, stratum=g["stratum"], cand_v2=r2.cand_id, cand_v5=r5.cand_id, v5_side="A" if v5_is_a else "B"))
    return S, K, short


def sheet(a):
    from e12_generate import test_pairs
    if (a.dir / "ab_sheet.csv").exists():
        raise SystemExit(f"이미 만들었다: {a.dir / 'ab_sheet.csv'}")
    C = {m: pd.read_csv(a.dir / m / "candidates.csv") for m in ("v2", "v5")}
    S, K, short = build_sheet(C["v2"], C["v5"], {p["pair_id"]: p for p in test_pairs()})
    pd.DataFrame(S).to_csv(a.dir / "ab_sheet.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(K).to_csv(a.dir / "ab_key.csv", index=False)
    (a.dir / "ab_guide.txt").write_text(GUIDE, encoding="utf-8")
    dump(a.dir / "ab_config.json", dict(items=len(S), per_cell=PER_CELL, short_cells=short, seed='stable_seed("e12", "ab")', share_min=SHARE_MIN, low_min=LOW_MIN,
                                        blank_sheet_sha256=sha(a.dir / "ab_sheet.csv"), key_sha256=sha(a.dir / "ab_key.csv"),
                                        candidates_sha256={m: sha(a.dir / m / "candidates.csv") for m in C}, made=date.today().isoformat()))
    print(f"평가지 {len(S)}문항 → {a.dir / 'ab_sheet.csv'}  짝을 못 채운 칸 {len(short)}개\n열쇠는 답을 고정할 때까지 커밋하지 않는다.")


def normalize(ans: pd.Series) -> pd.Series:
    return ans.astype(str).str.strip().str.upper().str.replace("＝", "=")


def freeze(a):
    man = a.dir / "ab_manifest.json"
    if man.exists():
        raise SystemExit(f"이미 고정했다: {man}")
    src = Path(a.sheet)
    S, B = (pd.read_csv(f, encoding="utf-8-sig", dtype=str, keep_default_na=False) for f in (src, a.dir / "ab_sheet.csv"))
    if list(S.columns) != list(B.columns) or len(S) != len(B):
        raise SystemExit("받은 평가지의 열이나 문항 수가 만든 평가지와 다르다")
    for c in ("번호", "쌍", "A", "B"):
        bad = S[c].str.strip() != B[c].str.strip()
        if bad.any():
            raise SystemExit(f"'{c}' 열이 만든 평가지와 다른 문항: {S.loc[bad, '번호'].tolist()[:10]}")
    ans = normalize(S["답"])
    if (~ans.isin(ANSWERS)).any():
        raise SystemExit(f"답이 A, B, = 가 아닌 문항: {S.loc[~ans.isin(ANSWERS), '번호'].tolist()}")
    saved = datetime.fromtimestamp(src.stat().st_mtime).isoformat(timespec="seconds")
    if src.resolve() != (a.dir / "ab_sheet.csv").resolve():
        shutil.copyfile(src, a.dir / "ab_sheet.csv")
    key = sha(a.dir / "ab_key.csv")
    if key != json.loads((a.dir / "ab_config.json").read_text(encoding="utf-8"))["key_sha256"]:
        raise SystemExit("열쇠가 평가지를 만든 뒤 바뀌었다")
    dump(man, dict(received=date.today().isoformat(), sheet_sha256=sha(a.dir / "ab_sheet.csv"), last_saved_by_rater=saved, key_sha256=key,
                   answers=ans.value_counts().to_dict(), note="연구자 블라인드 A/B 답. 채점하기 전에 고정했다. 판단에만 쓰고 결과 수치로 보고하지 않는다."))
    print(f"고정: {man}  답 {ans.value_counts().to_dict()}")


def result(S: pd.DataFrame, K: pd.DataFrame) -> dict:
    D = S.merge(K, left_on="번호", right_on="no")
    D["ans"] = normalize(D["답"])
    d = D[D.ans != "="].assign(v5=lambda x: (x.ans == x.v5_side).astype(float))

    def summ(x):
        g = x.groupby("pair_id").v5.agg(["sum", "count"])
        return dict(decided=len(x), v5=int(x.v5.sum()), share_v5=float(x.v5.mean()) if len(x) else None, ci=boot_ratio(g["sum"].to_numpy(), g["count"].to_numpy()))

    r = dict(items=len(D), ties=int((D.ans == "=").sum()), all=summ(d), by_stratum={s: summ(g) for s, g in d.groupby("stratum")},
             thresholds=dict(share_min=SHARE_MIN, low_min=LOW_MIN))
    r["passed"] = bool(len(d) and r["all"]["share_v5"] >= SHARE_MIN and r["all"]["ci"][0] > LOW_MIN)
    return r


def score(a):
    if (a.dir / "ab_result.json").exists():
        raise SystemExit("이미 채점했다. A/B는 한 번만 한다")
    if not (a.dir / "ab_manifest.json").exists():
        raise SystemExit("답을 먼저 고정한다(freeze)")
    man = json.loads((a.dir / "ab_manifest.json").read_text(encoding="utf-8"))
    for k, f in (("sheet_sha256", "ab_sheet.csv"), ("key_sha256", "ab_key.csv")):
        if man[k] != sha(a.dir / f):
            raise SystemExit(f"{f}가 고정한 뒤 바뀌었다")
    r = result(pd.read_csv(a.dir / "ab_sheet.csv", encoding="utf-8-sig", dtype={"답": str}, keep_default_na=False), pd.read_csv(a.dir / "ab_key.csv"))
    dump(a.dir / "ab_result.json", r)
    f = lambda x: f"{x['share_v5']:.3f} [{x['ci'][0]:.3f}, {x['ci'][1]:.3f}] ({x['v5']}/{x['decided']})"
    L = [f"# E12 A/B: {'통과' if r['passed'] else '실패'}", "", f"- v5를 고른 비율 {f(r['all'])}, 비슷함 {r['ties']}", f"- 기준: {SHARE_MIN} 이상, 하한 {LOW_MIN} 초과"]
    L += [f"- {s}: {f(x)}" for s, x in r["by_stratum"].items()]
    (a.dir / "table.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sheet", "freeze", "score"])
    ap.add_argument("--sheet", default=None, help="freeze: 연구자가 답을 적은 평가지")
    ap.add_argument("--dir", type=Path, default=AB_OUT, help="시험용: 다른 폴더에서 돌린다")
    a = ap.parse_args()
    if a.cmd == "freeze" and not a.sheet:
        ap.error("freeze에는 --sheet가 필요하다")
    dict(sheet=sheet, freeze=freeze, score=score)[a.cmd](a)


if __name__ == "__main__":
    main()
