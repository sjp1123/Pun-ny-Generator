"""E10 판정기 재검증 (docs/E10_DESIGN.md): 같은 칸 두 문장을 함께 보여 주는 짝 비교 판정이 연구자 판단과 맞는지 잰다.

  inputs   개발 비교표 → e10/dev_pairs.csv. 연구자의 기존 라벨 전부: A/B 238문항과 E5 칸 안 (성립, 실패) 짝
  judge    [GPU] 판정기 하나와 방식 하나(p1 p2 p3 짝 비교, c0 문장별 P(yes))로 비교마다 두 순서를 묻는다
           → results/e10/<dev|confirm>/judge_<판정기>_<방식>/ scores.csv, calls.jsonl, config.json
           --speed-check: 생각 모드 조합의 속도 시험(10회) → results/e10/dev/speed_<판정기>_<방식>.json
  dev      후보 조합 중 하나를 고르고 관문(개발 일치 ≥ 0.70)을 본다 → results/e10/dev/
  ---- 관문을 넘었을 때만 (experiments/e10_pairs.py로 새 40쌍, e8_generate.py --split e10으로 OLMo v2 후보) ----
  sheet    확인 평가지 180문항(160 + 반복 20) → results/e10/confirm/ab/, 판정할 비교표 → e10/confirm_pairs.csv
  freeze   연구자가 매긴 평가지를 받아 열쇠를 열기 전에 고정한다 → results/e10/confirm/ab/ab_manifest.json
  confirm  고른 조합과 phi-4 기준선을 새 A/B에서 한 번 잰다 → results/e10/confirm/

사용 (GPU PC, Ollama):
  python -X utf8 experiments/e10_judge.py judge --judge qwen3:32b --think false --method p1
  python -X utf8 experiments/e10_judge.py judge --judge qwen3:32b --think true --method p2 --speed-check
  python -X utf8 experiments/e10_judge.py judge --backend hf --judge microsoft/phi-4 --method c0 --split confirm
원래 PC: python -X utf8 experiments/e10_judge.py inputs | dev | sheet | confirm
         python -I -X utf8 experiments/e10_judge.py freeze --sheet <받은 평가지 경로>
"""
import argparse
import hashlib
import json
import re
import shutil
import sys
import time
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

from data import RESULTS
from e5 import stable_seed, write_config
from rules import dump

ROOT = Path(__file__).resolve().parents[1]
E10_DIR = ROOT / "e10"
PROMPTS = E10_DIR / "prompts"
DEV_PAIRS, CONF_PAIRS, SAMPLES = E10_DIR / "dev_pairs.csv", E10_DIR / "confirm_pairs.csv", E10_DIR / "samples.json"
OUT = RESULTS / "e10"
CONF_GEN = "olmo-2-0325-32b-instruct-4bit"
CONF_CANDS = OUT / "confirm" / CONF_GEN / "candidates.csv"
AB_DIR = OUT / "confirm" / "ab"
METHODS = ("p1", "p2", "p3", "c0")  # p: 짝 비교, c0: 문장별 P(yes)(기준선, E9 works_pair)
COMBOS = (("qwen3-32b", "p1"), ("qwen3-32b", "p2"), ("qwen3-32b", "p3"),
          ("gemma3-27b", "p1"), ("gemma3-27b", "p2"), ("gemma3-27b", "p3"),
          ("qwen3-32b-think", "p2"))  # 후보(실행 전 고정). 판정기 이름은 judge_tag
THINK_COMBO = ("qwen3-32b-think", "p2")
BASE = ("phi-4-4bit", "c0")
GATE, AB_MIN, LOW_MIN, THINK_MAX_SEC = 0.70, 0.65, 0.5, 60.0
N_FOLDS, N_EX, SPEED_CALLS = 5, 6, 10
PER_CELL, N_REPEAT, REPEAT_TAIL = 2, 20, 60  # 칸마다 문항 2개, 반복 20문항은 뒤쪽 60문항 사이에 섞는다
B_BOOT, SEED = 5000, 20261112
GUIDE = """E10 A/B 평가 방법
- 문항마다 같은 쌍과 같은 형식으로 만든 문장 두 개(A, B)가 있다. 두 문장은 같은 생성 방법에서 나왔다.
- '쓰인 단어 → 숨은 단어'와 두 단어의 뜻을 보고, 더 나은 말장난을 고른다.
  기준: 두 뜻이 모두 문장에서 서는가 → 문장이 자연스러운가 → 더 웃긴가 (이 순서로 무게를 둔다). E6~E8 A/B와 같다.
- '답' 열에 A, B, 또는 = (차이를 모르겠음)을 적는다. '근거' 열은 짧게 써도 되고 비워도 된다.
- 같은 문항이 A와 B를 바꿔 다시 나올 수 있다. 앞의 답을 찾아보지 말고 그때 보이는 대로 답한다.
- ab_key.csv, e10/confirm_pairs.csv, results/e10/의 다른 파일(후보 목록, 판정 결과)은 평가가 다 끝나기 전에는 열지 않는다.
- 엑셀에서 열고 같은 이름(CSV UTF-8)으로 저장한다.
"""


# ---------------------------------------------------------------- 비교표
def same_word(a: str, b: str) -> str:
    """두 문장의 쓰인 단어 표기. 같으면 그대로, 대소문자만 다르면 소문자, 아니면 첫째 것."""
    return a if a == b else (a.lower() if a.lower() == b.lower() else a)


def fold_of(pair_ids) -> dict:
    """쌍마다 묶음 번호(0..N_FOLDS-1). 고정 시드 순서로 돌아가며 나눠 묶음 크기를 맞춘다."""
    order = sorted(set(pair_ids), key=lambda p: (stable_seed("e10", "fold", p), p))
    return {p: i % N_FOLDS for i, p in enumerate(order)}


def inputs():
    from e6_scorer import judgeable, labels
    from e9_judge import AB_ROUNDS, ITEMS, PAIRS
    T = pd.read_csv(ITEMS).set_index("item_id")
    rows = []

    def add(cid, kind, rnd, half, cell, pid, x, y, correct, note=""):
        X, Y = T.loc[x], T.loc[y]
        rows.append(dict(cmp_id=cid, set=kind, round=rnd, half=half, cell=cell, pair_id=pid, x=x, y=y, text_x=X.text,
                         text_y=Y.text, w_p=same_word(str(X.w_p), str(Y.w_p)), w_a=X.w_a, g_p=X.g_p, g_a=X.g_a,
                         correct=correct, note=note))

    notes = {}
    for rnd, cfg in AB_ROUNDS.items():
        for r in pd.read_csv(RESULTS / cfg["ab"] / "ab_sheet.csv", encoding="utf-8-sig").to_dict("records"):
            n = r.get("근거")
            notes[(rnd, int(r["번호"]))] = n.strip() if isinstance(n, str) else ""
    P = pd.read_csv(PAIRS)
    for r in P[P.choice.isin(["A", "B"])].itertuples():
        add(f"ab:{r.round}:{r.no}", "ab", r.round, "", r.cell, r.pair_id, r.item_a, r.item_b,
            "x" if r.choice == "A" else "y", notes[(r.round, int(r.no))])
    L = labels()
    E = L[L.source == "P"].drop_duplicates(["cell", "cand_id"])
    skipped = 0
    for (pid, cell), g in E.groupby(["pair_id", "cell"]):
        for s in g[g.h_c == 1].cand_id:
            for f in g[g.h_c == 0].cand_id:
                if not (judgeable(T.loc[s]) and judgeable(T.loc[f])):
                    skipped += 1
                    continue
                s_first = stable_seed("e10", "order", s, f) % 2 == 0  # 성립 문장이 x인지 무작위
                x, y = (s, f) if s_first else (f, s)
                add(f"e5:{s}|{f}", "e5", "e5", g.half.iat[0], cell, pid, x, y, "x" if s_first else "y")
    D = pd.DataFrame(rows)
    fo = fold_of(D.pair_id)
    D["fold"] = D.pair_id.map(fo)
    if not D.cmp_id.is_unique:
        raise SystemExit("비교 id가 겹친다")
    E10_DIR.mkdir(exist_ok=True)
    D.to_csv(DEV_PAIRS, index=False)
    print(f"개발 비교 {len(D)}개 {D.set.value_counts().to_dict()}, E5 절반 {D[D.set == 'e5'].half.value_counts().to_dict()}, "
          f"판정할 수 없어 뺀 E5 짝 {skipped}, 정답 쪽 {D.correct.value_counts().to_dict()}, "
          f"묶음별 비교 수 {D.fold.value_counts().sort_index().to_dict()} → {DEV_PAIRS}")


# ---------------------------------------------------------------- 프롬프트
def prompt_text(name: str) -> str:
    return (PROMPTS / f"{name}.txt").read_text(encoding="utf-8").replace("\r\n", "\n").rstrip("\n")


def prompt_sha(method: str) -> dict:
    if method == "c0":
        from e6_scorer import prompt_sha as e6_sha
        return dict(c0=e6_sha()["c0"])
    names = [f"pair_{method}"] + (["pair_example"] if method == "p3" else [])
    return {n: hashlib.sha256(prompt_text(n).encode("utf-8")).hexdigest() for n in names}


def fill(t: str, kw: dict) -> str:
    return re.sub(r"\{(\w+)\}", lambda m: str(kw[m.group(1)]) if m.group(1) in kw else m.group(0), t)


def gloss(g) -> str:
    return f" (meaning: {g})" if isinstance(g, str) and g.strip() else ""


def pick_examples(D: pd.DataFrame, pool: pd.Series, tag: str) -> list[dict]:
    """p3 예시: pool 안의 A/B 문항 중 근거가 있는 것에서 연구자 답 A 3개, B 3개를 고정 시드로 고르고 순서를 섞는다."""
    E = D[pool & (D.set == "ab") & D.note.fillna("").astype(str).str.strip().ne("")]
    rng = np.random.default_rng(stable_seed("e10", "examples", tag))
    ex = []
    for side in ("x", "y"):
        g = E[E.correct == side].sort_values("cmp_id")
        if len(g) < N_EX // 2:
            raise ValueError(f"예시 후보가 모자란다: {side} {len(g)}")
        ex += g.iloc[rng.choice(len(g), N_EX // 2, replace=False)].to_dict("records")
    return [ex[i] for i in rng.permutation(len(ex))]


def examples_block(ex: list[dict]) -> str:
    t = prompt_text("pair_example")
    return "\n\n".join(fill(t, dict(n=i, w_p=e["w_p"], gp=gloss(e["g_p"]), w_a=e["w_a"], ga=gloss(e["g_a"]), text_a=e["text_x"],
                                    text_b=e["text_y"], answer="A" if e["correct"] == "x" else "B", note=e["note"]))
                       for i, e in enumerate(ex, 1))


def render_pair(method: str, r, order: str, examples: str = "") -> str:
    """order xy: x가 A, yx: y가 A."""
    a, b = (r.text_x, r.text_y) if order == "xy" else (r.text_y, r.text_x)
    return fill(prompt_text(f"pair_{method}"), dict(w_p=r.w_p, gp=gloss(r.g_p), w_a=r.w_a, ga=gloss(r.g_a), text_a=a, text_b=b,
                                                    examples=examples))


def parse_choice(ans: str) -> str | None:
    """생각 모드 답에서 마지막 A 또는 B. 없으면 None."""
    m = re.findall(r"\b([AB])\b", str(ans or ""))
    return m[-1] if m else None


# ---------------------------------------------------------------- 점수
def order_logit(rec: dict) -> tuple[float, bool]:
    """한 순서의 log P(A) − log P(B). 한쪽이 상위 20개에 없으면 가장 낮은 로그 확률(실제 값의 상한)로 둔다. → (값, 상한을 썼나)"""
    a, b, f = rec.get("lp_a"), rec.get("lp_b"), rec.get("floor")
    if a is None and b is None:
        return float("nan"), False
    return (a if a is not None else f) - (b if b is not None else f), a is None or b is None


def pair_logit_score(z_xy: float, z_yx: float) -> float:
    """x를 고를 점수: 두 순서의 로그 오즈 평균 (z_xy − z_yx) / 2를 0~1로. 자리 편향은 두 순서에 같이 더해져 지워진다.
    한 순서만 있으면 그 순서만 쓴다."""
    v = [z for z in (z_xy, -z_yx) if not np.isnan(z)]
    return float(1 / (1 + np.exp(-np.mean(v)))) if v else float("nan")


def pair_score(p_xy: float, p_yx: float) -> float:
    """x를 고를 확률: x가 A일 때 P(A)와, y가 A일 때 1 − P(A)의 평균. 한쪽이 없으면 남은 쪽, 둘 다 없으면 nan."""
    v = [p for p in (p_xy, None if p_yx is None or np.isnan(p_yx) else 1 - p_yx) if p is not None and not np.isnan(p)]
    return float(np.mean(v)) if v else float("nan")


def pointwise_sx(D: pd.DataFrame, p_yes: pd.Series) -> pd.Series:
    """문장별 P(yes)로 x를 고르는 점수: x가 높으면 1, 낮으면 0, 같거나 없으면 0.5."""
    d = D.x.map(p_yes).to_numpy(float) - D.y.map(p_yes).to_numpy(float)
    return pd.Series(np.where(np.isnan(d), 0.5, np.where(d > 0, 1.0, np.where(d < 0, 0.0, 0.5))), index=D.cmp_id.to_numpy())


def agree_frame(D: pd.DataFrame, s_x: pd.Series) -> pd.DataFrame:
    """정답 쪽 점수가 0.5보다 크면 1, 작으면 0, 같거나 없으면 0.5."""
    s = D.cmp_id.map(s_x).to_numpy(float)
    pc = np.where(D.correct.to_numpy() == "x", s, 1 - s)
    return D.assign(s_x=s, agree=np.where(np.isnan(pc), 0.5, np.where(pc > 0.5, 1.0, np.where(pc < 0.5, 0.0, 0.5))))


def boot_ratio(num: np.ndarray, den: np.ndarray) -> list:
    from e9_judge import boot_ratio as b
    return b(num, den)


def summary(A: pd.DataFrame) -> dict:
    """일치와 쌍 묶음 재표집 95% 구간. A는 agree_frame 결과."""
    if not len(A):
        return dict(n=0, agree=np.nan, ci=[np.nan, np.nan], ties=0)
    g = A.groupby("pair_id").agree.agg(["sum", "count"])
    return dict(n=len(A), agree=float(A.agree.mean()), ci=boot_ratio(g["sum"].to_numpy(float), g["count"].to_numpy(float)),
                ties=int((A.agree == 0.5).sum()), pairs=len(g))


# ---------------------------------------------------------------- 판정
def judge_tag(a) -> str:
    from e5_gen import tag_of
    return (tag_of(a.judge) + ("-think" if a.think == "true" else "") + ("-4bit" if a.backend == "hf" and not a.no_4bit else "")
            + ("-dq" if a.double_quant else "") + (f"-limit{a.limit}" if a.limit else ""))


def load_pairs(split: str) -> pd.DataFrame:
    f = DEV_PAIRS if split == "dev" else CONF_PAIRS
    if not f.exists():
        raise SystemExit(f"비교표가 없다: {f}")
    return pd.read_csv(f, keep_default_na=False, na_values=[""])


def judge(a):
    from e5_gen import Generator
    from e5_generate import Log
    D = load_pairs(a.split)
    if a.limit:
        D = D.groupby("set").head(a.limit)
    if a.speed_check:
        if a.split != "dev":
            raise SystemExit("--speed-check는 dev에서만")
        D = D[D.set == "ab"].head(SPEED_CALLS // 2)
    think = a.think == "true"
    if think and a.method == "c0":
        raise SystemExit("생각 모드는 짝 비교에만 쓴다")
    tag = judge_tag(a)
    out = OUT / a.split / f"judge_{tag}_{a.method}"
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out / "calls.jsonl", key="call_id")
    st = dict(gen=None, new=0, sec=[])

    def get_gen():
        if st["gen"] is None:
            st["gen"] = Generator(a.backend, a.judge, a.device, think=None if a.think is None else think,
                                  load_4bit=a.backend == "hf" and not a.no_4bit, double_quant=a.double_quant)
        return st["gen"]

    def call(cid, prompt, pointwise=False):
        rec = log.rec.get(cid)
        if rec is None:
            g, t0 = get_gen(), time.time()
            if pointwise:
                r = g.yes_prob(prompt)
                rec = dict(call_id=cid, p=r["p_yes"], mass=r["mass"], top=r["top"])
            elif think:
                ans = g.chat(prompt, seed=0, temperature=0, max_new_tokens=a.max_tokens, system=None)
                ch = parse_choice(ans)
                rec = dict(call_id=cid, p={"A": 1.0, "B": 0.0}.get(ch, float("nan")), answer=ans, choice=ch,
                           thinking=g.last_thinking)
            else:
                r = g.choice_prob(prompt, ("a", "b"))
                rec = dict(call_id=cid, p=r["p"], mass=r["mass"], top=r["top"], lp_a=r["lp1"], lp_b=r["lp2"], floor=r["floor"],
                           top_k=r["top_k"])
            rec["sec"] = round(time.time() - t0, 2)
            log.add(rec)
            st["new"] += 1
            st["sec"].append(rec["sec"])
        return rec

    t0, rows = time.time(), []
    if a.method == "c0":  # 문장별 P(yes) → 비교 점수
        from e6_scorer import judgeable, render
        items = {}
        for r in D.itertuples():
            for side in ("x", "y"):
                items[getattr(r, side)] = SimpleNamespace(text=getattr(r, f"text_{side}"), w_p=r.w_p, w_a=r.w_a, g_p=r.g_p, g_a=r.g_a)
        p_yes = {}
        for i, (iid, it) in enumerate(items.items(), 1):
            p_yes[iid] = call(f"c0|{iid}", render("c0", it), pointwise=True)["p"] if judgeable(it) else np.nan
            if i % 50 == 0:
                print(f"  문장 {i}/{len(items)}  새로 {st['new']}  {(time.time() - t0) / 60:.1f}분", flush=True)
        s = pointwise_sx(D, pd.Series(p_yes))
        rows = [dict(cmp_id=r.cmp_id, p_x=p_yes[r.x], p_y=p_yes[r.y], s_x=s[r.cmp_id]) for r in D.itertuples()]
    else:
        ex_cache = {}
        full = load_pairs("dev") if a.method == "p3" else None

        def examples(r) -> str:
            if a.method != "p3":
                return ""
            k = r.fold if a.split == "dev" else "confirm"
            if k not in ex_cache:
                pool = full.fold != k if a.split == "dev" else pd.Series(True, index=full.index)
                ex_cache[k] = examples_block(pick_examples(full, pool, f"{a.split}:{k}"))
            return ex_cache[k]

        for i, r in enumerate(D.itertuples(), 1):
            rc = {o: call(f"{a.method}|{r.cmp_id}|{o}", render_pair(a.method, r, o, examples(r))) for o in ("xy", "yx")}
            if think:  # 답 문자열: A면 1, B면 0
                row = dict(p_xy=rc["xy"]["p"], p_yx=rc["yx"]["p"], s_x=pair_score(rc["xy"]["p"], rc["yx"]["p"]), bound=False)
            else:
                (zx, bx), (zy, by) = order_logit(rc["xy"]), order_logit(rc["yx"])
                row = dict(p_xy=rc["xy"]["p"], p_yx=rc["yx"]["p"], z_xy=zx, z_yx=zy, s_x=pair_logit_score(zx, zy), bound=bx or by,
                           mass=min(rc["xy"]["mass"], rc["yx"]["mass"]))
            rows.append(dict(cmp_id=r.cmp_id, **row))
            if i % 25 == 0:
                el = (time.time() - t0) / 60
                print(f"  {i}/{len(D)}  새로 {st['new']}  {el:.1f}분", flush=True)
    S = pd.DataFrame(rows)
    if a.speed_check:
        sec = [log.rec[f"{a.method}|{c}|{o}"]["sec"] for c in D.cmp_id for o in ("xy", "yx")]
        res = dict(judge=tag, method=a.method, calls=len(sec), mean_sec=float(np.mean(sec)), max_sec=THINK_MAX_SEC,
                   run_full=bool(np.mean(sec) <= THINK_MAX_SEC),
                   no_answer=sum(log.rec[f"{a.method}|{c}|{o}"].get("choice") is None for c in D.cmp_id for o in ("xy", "yx")),
                   answers=[log.rec[f"{a.method}|{c}|{o}"].get("choice")
                                                                       for c in D.cmp_id for o in ("xy", "yx")])
        dump(OUT / "dev" / f"speed_{tag}_{a.method}.json", res)
        print(f"속도 시험: {len(sec)}회 평균 {res['mean_sec']:.1f}초 → {'전체 실행' if res['run_full'] else '후보에서 뺀다'} "
              f"(기준 {THINK_MAX_SEC:.0f}초)", flush=True)
        return
    S.to_csv(out / "scores.csv", index=False)
    print(f"{out.name}: 비교 {len(S)}, 점수 없음 {int(S.s_x.isna().sum())}, x 점수 평균 {S.s_x.mean():.3f}, "
          + (f"상한을 쓴 비교 {int(S.bound.sum())}, A·B 확률 합 중앙값 {S['mass'].median():.3f}, " if "mass" in S else "")
          + f"새 호출 {st['new']}" + (f" (1회 평균 {np.mean(st['sec']):.1f}초)" if st["sec"] else "")
          + f", {(time.time() - t0) / 60:.1f}분", flush=True)
    if st["gen"] is None and (out / "config.json").exists():  # 모두 기록에서 읽은 재실행이면 처음 실행의 기록을 둔다
        return
    info = st["gen"].info if st["gen"] is not None else dict(backend=a.backend, model=a.judge, note="모두 기록에서 읽음")
    write_config(out, dict(judge=info, think=a.think, method=a.method, prompt_sha256=prompt_sha(a.method), split=a.split,
                           pairs=(DEV_PAIRS if a.split == "dev" else CONF_PAIRS).relative_to(ROOT).as_posix(), n_pairs=len(D),
                           limit=a.limit, scoring="첫 토큰 상위 20개의 A·B 로그 확률 차를 두 순서로 평균(빠진 쪽은 가장 낮은 로그 확률). 생각 모드는 답 문자열 A=1, B=0의 두 순서 평균"))


def combo_scores(split: str, judge: str, method: str, D: pd.DataFrame) -> pd.Series | None:
    """조합의 비교별 x 점수. dev의 phi-4 등 E9 문장별 점수는 E9 결과에서 바로 만든다."""
    f = OUT / split / f"judge_{judge}_{method}" / "scores.csv"
    if f.exists():
        return pd.read_csv(f).set_index("cmp_id").s_x
    if split == "dev" and method in ("c0", "c1"):
        from e9_judge import scores
        p = scores(judge, method)
        return None if p is None else pointwise_sx(D, p)
    return None


def combo_diag(split: str, judge: str, method: str) -> dict:
    """짝 비교 판정의 진단: 상한을 쓴 비교 비율, 두 순서 중 작은 A·B 확률 합의 중앙값."""
    f = OUT / split / f"judge_{judge}_{method}" / "scores.csv"
    if not f.exists():
        return {}
    S = pd.read_csv(f)
    return dict(bound=float(S.bound.mean()) if "bound" in S else np.nan,
                mass_median=float(S["mass"].median()) if "mass" in S else np.nan)


def fmt(v, d=3):
    return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"


# ---------------------------------------------------------------- 개발
def dev(a):
    D = load_pairs("dev")
    od = OUT / "dev"
    res, skipped = {}, {}
    for j, m in COMBOS:
        s = combo_scores("dev", j, m, D)
        if s is None:
            sp = od / f"speed_{j}_{m}.json"
            if (j, m) == THINK_COMBO and sp.exists() and not json.loads(sp.read_text(encoding="utf-8"))["run_full"]:
                skipped[f"{j}:{m}"] = json.loads(sp.read_text(encoding="utf-8"))
                continue
            raise SystemExit(f"판정 결과가 없다: {j}:{m}. 후보는 모두 있어야 한다(생각 모드 조합은 속도 시험에서 빠졌을 때만 없어도 된다).")
        res[f"{j}:{m}"] = s
    ref = {f"{j}:{q}": combo_scores("dev", j, q, D) for j, q in [BASE, ("gemma3-27b", "c0"), ("gemma3-27b", "c1"),
                                                                ("qwen3-32b", "c0"), ("qwen3-32b", "c1")]}
    if ref[f"{BASE[0]}:{BASE[1]}"] is None:
        raise SystemExit("phi-4 기준선 점수(E9)가 없다")

    def metrics(s):
        A = agree_frame(D, s)
        return dict(all=summary(A), ab=summary(A[A.set == "ab"]), e5=summary(A[A.set == "e5"]),
                    by_round=A.groupby("round").agree.mean().round(4).to_dict())

    M = {k: dict(metrics(s), diag=combo_diag("dev", *k.rsplit(":", 1))) for k, s in res.items()}
    R = {k: metrics(s) for k, s in ref.items() if s is not None}
    best = max(M, key=lambda k: (M[k]["all"]["agree"], M[k]["ab"]["agree"]))
    j, m = best.rsplit(":", 1)
    passed = M[best]["all"]["agree"] >= GATE
    out = dict(chosen=dict(judge=j, method=m), gate=GATE, passed=passed, metrics=M, reference_pointwise=R, skipped=skipped,
               n=len(D), rule="개발 비교 전체 일치가 가장 높은 조합, 같으면 A/B 부분 일치. 관문: 고른 조합의 전체 일치 ≥ 0.70")
    od.mkdir(parents=True, exist_ok=True)
    dump(od / "metrics.json", out)
    lines = [f"# E10 개발 (비교 {len(D)}개: A/B {int((D.set == 'ab').sum())}, E5 칸 안 {int((D.set == 'e5').sum())})", "",
             "| 조합 | 전체 일치 [95%] | A/B 부분 | E5 부분 | 상한 쓴 비율 | A·B 확률 합 |", "|---|---|---|---|---|---|"]
    for k, v in list(M.items()) + [(f"{k} (참고, 문장별)", v) for k, v in R.items()]:
        dg = v.get("diag", {})
        lines.append(f"| {k} | {fmt(v['all']['agree'])} [{fmt(v['all']['ci'][0])}, {fmt(v['all']['ci'][1])}] | "
                     f"{fmt(v['ab']['agree'])} | {fmt(v['e5']['agree'])} | {fmt(dg.get('bound'), 2)} | {fmt(dg.get('mass_median'), 2)} |")
    if skipped:
        lines += ["", f"속도 시험에서 뺀 조합: " + ", ".join(f"{k} (1회 평균 {v['mean_sec']:.0f}초)" for k, v in skipped.items())]
    lines += ["", f"고름: {best}, 전체 일치 {fmt(M[best]['all']['agree'])} → 관문 {GATE} {'통과: 확인 평가지를 만든다' if passed else '실패: 멈춘다'}"]
    (od / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_config(od, dict(combos=COMBOS, base=BASE, gate=GATE, pairs=DEV_PAIRS.relative_to(ROOT).as_posix()))
    print("\n".join(lines))


# ---------------------------------------------------------------- 확인 평가지
def build_sheet(C: pd.DataFrame, gl: dict, seed_tag: str = "sheet") -> tuple[list, list]:
    """칸마다 후보를 섞어 겹치지 않는 짝 PER_CELL개(A/B 무작위). 원 문항을 섞고, 앞쪽 원 문항 N_REPEAT개를 A/B를 바꿔
    뒤쪽 REPEAT_TAIL문항 사이에 섞는다(반복이 원 문항보다 늘 20문항 이상 뒤). → 평가지 행, 열쇠 행"""
    rng = np.random.default_rng(stable_seed("e10", seed_tag))
    O = []
    for cell in sorted(C.cell.unique()):
        g = C[C.cell == cell].sort_values("cand_id")
        idx = rng.permutation(len(g))
        for k in range(min(PER_CELL, len(g) // 2)):
            p, q = g.iloc[idx[2 * k]], g.iloc[idx[2 * k + 1]]
            if rng.integers(2):
                p, q = q, p
            O.append(dict(cell=cell, pair_id=p.pair_id, format=p.format, a=p, b=q))
    O = [O[i] for i in rng.permutation(len(O))]
    cut = max(len(O) - REPEAT_TAIL, 0)
    src = rng.choice(max(cut - 20, min(N_REPEAT, len(O))), min(N_REPEAT, len(O)), replace=False)
    R = [dict(O[i], a=O[i]["b"], b=O[i]["a"], repeat_of=i) for i in sorted(src)]
    tail = O[cut:] + R
    final = O[:cut] + [tail[i] for i in rng.permutation(len(tail))]
    no_of = {id(o): n for n, o in enumerate(final, 1)}
    sheet, key = [], []
    for n, o in enumerate(final, 1):
        g = gl.get(o["pair_id"], {})
        sheet.append({"번호": n, "쌍": f"{g.get('w_p', o['a'].w_p)} → {g.get('w_a', o['a'].w_a)}", "w_p 뜻": g.get("gloss_p", ""),
                      "w_a 뜻": g.get("gloss_a", ""), "A": o["a"].text, "B": o["b"].text, "답": "", "근거": ""})
        rep = o.get("repeat_of")
        key.append(dict(no=n, cell=o["cell"], pair_id=o["pair_id"], format=o["format"], stratum=g.get("stratum"),
                        cand_a=o["a"].cand_id, cand_b=o["b"].cand_id,
                        repeat_of=no_of[id(O[rep])] if rep is not None else None))
    return sheet, key


def confirm_pairs(key: pd.DataFrame, C: pd.DataFrame, gl: dict) -> pd.DataFrame:
    """판정할 확인 비교표(반복 문항 제외). x = 원 문항의 A."""
    C = C.set_index("cand_id")
    rows = []
    for r in key[key.repeat_of.isna()].itertuples():
        X, Y, g = C.loc[r.cand_a], C.loc[r.cand_b], gl.get(r.pair_id, {})
        rows.append(dict(cmp_id=f"c:{r.no}", set="confirm", round="confirm", half="", cell=r.cell, pair_id=r.pair_id, x=r.cand_a,
                         y=r.cand_b, text_x=X.text, text_y=Y.text, w_p=same_word(str(X.pun_word), str(Y.pun_word)), w_a=X.w_a,
                         g_p=g.get("gloss_p", ""), g_a=g.get("gloss_a", ""), correct="", note="", fold=-1, format=r.format,
                         stratum=r.stratum))
    return pd.DataFrame(rows)


def sheet(a):
    ch = json.loads((OUT / "dev" / "metrics.json").read_text(encoding="utf-8"))
    if not ch["passed"]:
        raise SystemExit("개발 관문을 넘지 못했다. 확인 평가지는 만들지 않는다.")
    if (AB_DIR / "ab_sheet.csv").exists() and not a.force:
        raise SystemExit(f"이미 만들었다: {AB_DIR}")
    gl = {p["pair_id"]: p for p in json.loads(SAMPLES.read_text(encoding="utf-8"))["confirm"]}
    C = pd.read_csv(CONF_CANDS)
    S, K = build_sheet(C, gl)
    K = pd.DataFrame(K)
    AB_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(S).to_csv(AB_DIR / "ab_sheet.csv", index=False, encoding="utf-8-sig")
    K.to_csv(AB_DIR / "ab_key.csv", index=False)
    (AB_DIR / "ab_guide.txt").write_text(GUIDE, encoding="utf-8")
    confirm_pairs(K, C, gl).to_csv(CONF_PAIRS, index=False)
    sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
    dump(AB_DIR / "ab_config.json", dict(candidates=CONF_CANDS.relative_to(ROOT).as_posix(), per_cell=PER_CELL, repeats=N_REPEAT,
                                         seed='stable_seed("e10", "sheet")', items=len(S), originals=int(K.repeat_of.isna().sum()),
                                         sheet_sha256=sha(AB_DIR / "ab_sheet.csv"), key_sha256=sha(AB_DIR / "ab_key.csv"),
                                         confirm_pairs_sha256=sha(CONF_PAIRS), made=date.today().isoformat()))
    print(f"평가지 {len(S)}문항(원 {int(K.repeat_of.isna().sum())}, 반복 {int(K.repeat_of.notna().sum())}) → {AB_DIR / 'ab_sheet.csv'}\n"
          f"열쇠와 {CONF_PAIRS.name}는 답을 고정할 때까지 커밋하지 않는다.")


def freeze(a):
    """받은 평가지(내려받은 파일이라 python -I로 돌린다)를 확인해 ab_sheet.csv 자리에 두고, 열쇠를 열기 전에 해시를 남긴다."""
    man = AB_DIR / "ab_manifest.json"
    if man.exists() and not a.force:
        raise SystemExit(f"이미 고정했다: {man}")
    src = Path(a.sheet)
    S = pd.read_csv(src, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    B = pd.read_csv(AB_DIR / "ab_sheet.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
    if list(S.columns) != list(B.columns) or len(S) != len(B):
        raise SystemExit("받은 평가지의 열이나 문항 수가 만든 평가지와 다르다")
    for c in ("번호", "쌍", "A", "B"):
        bad = (S[c].str.strip() != B[c].str.strip())
        if bad.any():
            raise SystemExit(f"'{c}' 열이 만든 평가지와 다른 문항: {S.loc[bad, '번호'].tolist()[:10]}")
    ans = S["답"].str.strip().str.upper().str.replace("＝", "=")
    if (~ans.isin(["A", "B", "="])).any():
        raise SystemExit(f"답이 A, B, = 가 아닌 문항: {S.loc[~ans.isin(['A', 'B', '=']), '번호'].tolist()}")
    saved = datetime.fromtimestamp(src.stat().st_mtime).isoformat(timespec="seconds")
    shutil.copyfile(src, AB_DIR / "ab_sheet.csv")
    sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
    dump(man, dict(received=date.today().isoformat(), sheet_sha256=sha(AB_DIR / "ab_sheet.csv"), last_saved_by_rater=saved,
                   key_sha256=sha(AB_DIR / "ab_key.csv"), confirm_pairs_sha256=sha(CONF_PAIRS), answers=ans.value_counts().to_dict(),
                   note="연구자 블라인드 A/B 답. 답을 받을 때까지 열쇠와 확인 판정 결과는 없거나 열지 않았다. 판단에만 쓰고 결과 수치로 보고하지 않는다."))
    print(f"고정: {man}  답 {ans.value_counts().to_dict()}")


# ---------------------------------------------------------------- 확인
def answers(S: pd.DataFrame, K: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """원 문항(정답 쪽 x/y, = 답은 뺀다), 반복 짝(원 답, 반복 답), 원 문항 중 = 답 수."""
    X = S.merge(K, left_on="번호", right_on="no")
    X["ans"] = X["답"].astype(str).str.strip().str.upper().str.replace("＝", "=")
    O = X[X.repeat_of.isna()]
    dec = O[O.ans.isin(["A", "B"])].assign(cmp_id=lambda d: "c:" + d.no.astype(int).astype(str),
                                           correct=lambda d: np.where(d.ans == "A", "x", "y"))
    R = X[X.repeat_of.notna()].astype({"repeat_of": int}).merge(
        X[["no", "ans"]].rename(columns={"no": "orig", "ans": "ans_orig"}), left_on="repeat_of", right_on="orig")
    return dec, R, int((O.ans == "=").sum())


def self_agreement(R: pd.DataFrame) -> dict:
    """반복 문항: 두 번 모두 A/B로 답한 것 중 같은 문장을 고른 비율(반복은 A/B가 바뀌어 있다)."""
    d = R[R.ans.isin(["A", "B"]) & R.ans_orig.isin(["A", "B"])]
    same = (d.ans != d.ans_orig)  # 자리가 바뀌었으므로 다른 글자가 같은 문장
    return dict(n=len(R), both_decided=len(d), same=float(same.mean()) if len(d) else np.nan,
                exact_answer_same=float((R.ans.map({"A": "B", "B": "A", "=": "="}) == R.ans_orig).mean()) if len(R) else np.nan)


def confirm(a):
    oc = OUT / "confirm"
    if (oc / "metrics.json").exists() and not a.force:
        raise SystemExit(f"이미 쟀다: {oc}. 확인은 한 번만 잰다.")
    man = json.loads((AB_DIR / "ab_manifest.json").read_text(encoding="utf-8"))
    sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
    for k, f in (("sheet_sha256", AB_DIR / "ab_sheet.csv"), ("key_sha256", AB_DIR / "ab_key.csv"),
                 ("confirm_pairs_sha256", CONF_PAIRS)):
        if man[k] != sha(f):
            raise SystemExit(f"{f.name}가 고정한 뒤 바뀌었다")
    ch = json.loads((OUT / "dev" / "metrics.json").read_text(encoding="utf-8"))
    c = ch["chosen"]
    S = pd.read_csv(AB_DIR / "ab_sheet.csv", encoding="utf-8-sig", dtype={"답": str}, keep_default_na=False)
    K = pd.read_csv(AB_DIR / "ab_key.csv")
    dec, R, n_tie = answers(S, K)
    P = load_pairs("confirm").drop(columns=["correct"]).merge(dec[["cmp_id", "correct"]], on="cmp_id")
    s, sb = combo_scores("confirm", c["judge"], c["method"], P), combo_scores("confirm", *BASE, P)
    if s is None or sb is None:
        raise SystemExit("확인 판정 결과가 없다(고른 조합과 phi-4 c0 둘 다 필요)")
    A, Ab = agree_frame(P, s), agree_frame(P, sb)
    m, mb = summary(A), summary(Ab)
    crit = dict(agree_min=m["agree"] >= AB_MIN, ci_low_above_chance=m["ci"][0] > LOW_MIN, over_phi4=m["agree"] > mb["agree"])
    res = dict(chosen=c, judge=m, base=mb, criteria=crit, passed=all(crit.values()), ties_excluded=n_tie,
               self_agreement=self_agreement(R), by_format={f: summary(g) for f, g in A.groupby("format")},
               by_stratum={f: summary(g) for f, g in A.groupby("stratum")}, thresholds=dict(agree_min=AB_MIN, ci_low=LOW_MIN))
    dump(oc / "metrics.json", res)
    sa = res["self_agreement"]
    lines = [f"# E10 확인: {c['judge']}:{c['method']} — {'통과' if res['passed'] else '실패'}", "",
             "| 기준 | 판정기 | phi-4 기준선 | 기준 | 넘음 |", "|---|---|---|---|---|",
             f"| 새 A/B 일치 ({m['n']}문항) | {fmt(m['agree'])} [{fmt(m['ci'][0])}, {fmt(m['ci'][1])}] | {fmt(mb['agree'])} | "
             f"≥ {AB_MIN}, 하한 > {LOW_MIN}, phi-4보다 높음 | {res['passed']} |", "",
             f"연구자 자기 일치(반복 {sa['n']}문항 중 두 번 다 고른 {sa['both_decided']}): {fmt(sa['same'])}",
             "형식별: " + ", ".join(f"{k} {fmt(v['agree'])} ({v['n']})" for k, v in res["by_format"].items()),
             "층별: " + ", ".join(f"{k} {fmt(v['agree'])} ({v['n']})" for k, v in res["by_stratum"].items())]
    (oc / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_config(oc, dict(chosen=c, base=BASE, manifest=man))
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["inputs", "judge", "dev", "sheet", "freeze", "confirm"])
    ap.add_argument("--backend", default="ollama", choices=["hf", "ollama"])
    ap.add_argument("--judge", default=None, help="Ollama 모델 이름(qwen3:32b) 또는 HF 이름(microsoft/phi-4)")
    ap.add_argument("--method", default="p1", choices=list(METHODS))
    ap.add_argument("--split", default="dev", choices=["dev", "confirm"])
    ap.add_argument("--think", default=None, choices=["true", "false"])
    ap.add_argument("--max-tokens", type=int, default=4096, help="생각 모드에서 생각과 답을 합친 최대 토큰")
    ap.add_argument("--no-4bit", action="store_true", help="hf에서 NF4를 끈다")
    ap.add_argument("--double-quant", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--limit", type=int, default=None, help="시험용: 묶음(ab/e5)마다 앞의 몇 비교만 (폴더에 -limitN)")
    ap.add_argument("--speed-check", action="store_true", help=f"생각 모드 속도 시험: A/B 앞 {SPEED_CALLS // 2}비교 × 두 순서")
    ap.add_argument("--sheet", default=None, help="freeze: 연구자가 답을 적은 평가지 경로")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.cmd == "judge" and not a.judge:
        ap.error("judge에는 --judge가 필요하다")
    if a.cmd == "freeze" and not a.sheet:
        ap.error("freeze에는 --sheet가 필요하다")
    {"inputs": inputs, "judge": lambda: judge(a), "dev": lambda: dev(a), "sheet": lambda: sheet(a), "freeze": lambda: freeze(a),
     "confirm": lambda: confirm(a)}[a.cmd]()


if __name__ == "__main__":
    main()
