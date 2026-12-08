"""E7 생성 (docs/E7_DESIGN.md 7절). GPU 메모리 때문에 단계마다 모델 하나만 올리는 하위 명령으로 나눈다(7절 머리).

  frames      [생성기]  F1 구절 찾기(w_a만 봄)                          → v4/<gen>/frames.jsonl
  frame_gate  [청자]    F2 바꾸기·품사·구절 관문(구절 하나만, 문맥 없음)    → v4/<gen>/frames_gate.csv
  scenes      [생성기]  F3 장면(w_p와 frame_p만 봄)                     → v4/<gen>/scenes.jsonl
  scene_dp    [언어 모델] F3 Δ_p_frame. 8.2가 통과하지 못해 기록만 한다   → v4/<gen>/scenes_dp.csv
  write       [생성기]  F4 앞부분 쓰기 + F5 최종 검사                     → v4/<gen>/attempts.jsonl, candidates.csv, cells.csv
  v2          [생성기]  대조군 v2(E5 설정 + 뜻풀이·메타 검사, 7.8)         → v2/<gen>/attempts.jsonl, candidates.csv, cells.csv
  score       [청자]    F6 두 방식 후보의 관문·log F_→, Δ_p(기록)        → scores/<gen>/scores.csv
  report      [CPU]     파일럿 A 기준(9.1)과 진단                         → v4/<gen>/pilotA.json
  select      [CPU]     pilot_extra에서 말장난 가능 쌍을 뽑힌 순서대로 골라 파일럿 B를 20쌍으로 채움(9.3b) → v4/<gen>/selected.json
  --only-selected       write·v2를 selected.json의 쌍에만 돌림 (pilot_extra)
결과 폴더: results/e7/<split>/. 각 단계는 앞 단계의 기록 파일을 읽고, 끝난 호출은 기록에서 읽어 다시 부르지 않는다.
LLM 단계 프롬프트에는 다른 쪽 단어가 들어가지 않는지 부르기 전에 검사한다(11절 1). 걸리면 멈춘다.

사용 (GPU, 순서대로):
  python -X utf8 experiments/e7_generate.py frames     --split pilot --model allenai/OLMo-2-0325-32B-Instruct --load-4bit
  python -X utf8 experiments/e7_generate.py frame_gate --split pilot
  python -X utf8 experiments/e7_generate.py scenes     --split pilot --model allenai/OLMo-2-0325-32B-Instruct --load-4bit
  python -X utf8 experiments/e7_generate.py scene_dp   --split pilot
  python -X utf8 experiments/e7_generate.py write      --split pilot --model allenai/OLMo-2-0325-32B-Instruct --load-4bit
  python -X utf8 experiments/e7_generate.py v2         --split pilot --model allenai/OLMo-2-0325-32B-Instruct --load-4bit
  python -X utf8 experiments/e7_generate.py score      --split pilot
  python -X utf8 experiments/e7_generate.py report     --split pilot
(CPU 시험) --backend ollama --model qwen3.5:4b --think false --gen qwen3.5-4b --limit 2 --max-calls 6, 청자는 --listener pythia-160m
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

from data import RESULTS
from e5 import stable_seed
from e5_generate import Log
import e7

FORMATS = ("riddle", "oneliner")
F1_DECODE = dict(temperature=0.7, top_p=1.0, max_new_tokens=200)
F3_DECODE = dict(temperature=0.8, top_p=1.0, max_new_tokens=80)
F4_DECODE = dict(temperature=0.9, top_p=1.0, max_new_tokens=60)
F3_TRIES, N_CAND, MAX_CALLS, PER_FRAME_CAP = 2, 10, 60, 4
PILOT_B_PAIRS = 20  # 9.3b: 파일럿 B에 쓸 말장난 가능 쌍 수
SAMPLES = e7.E7_DIR / "samples.json"


class Leak(RuntimeError):
    pass


def pairs(a, selected_only: bool | None = None) -> list[dict]:
    ps = json.loads(SAMPLES.read_text(encoding="utf-8"))[a.split]
    ps = ps[: a.limit] if a.limit else ps
    if a.only_selected if selected_only is None else selected_only:
        sel = set(json.loads((dirs(a)["v4"] / "selected.json").read_text(encoding="utf-8"))["selected"])
        ps = [p for p in ps if p["pair_id"] in sel]
    return ps


def dirs(a) -> dict:
    gen = a.gen + (f"-limit{a.limit}" if a.limit else "")
    base = RESULTS / "e7" / a.split
    d = dict(v4=base / "v4" / gen, v2=base / "v2" / gen, scores=base / "scores" / gen)
    for p in d.values():
        p.mkdir(parents=True, exist_ok=True)
    return d


def generator(a):
    from e5_gen import Generator
    return Generator(a.backend, a.model, a.device, think=None if a.think is None else a.think == "true", load_4bit=a.load_4bit)


def guard(p: str, *forbidden: str) -> str:
    if e7.leaks(p, *forbidden):
        raise Leak(f"프롬프트에 금지된 단어가 들어 있다(11절 1): {forbidden}")
    return p


def config(a, out: Path, step: str, **extra):
    """단계마다 config_<단계>.json: 설정, 시드, 커밋 해시(dirty 여부), 명령줄."""
    from rules import SEED, dump, git_state
    samples_sha = hashlib.sha256(SAMPLES.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    dump(out / f"config_{step}.json", dict(step=step, split=a.split, gen=a.gen, limit=a.limit, prompts_sha256=e7.prompt_hashes(),
                                          samples_sha256=samples_sha, seed=SEED, git=git_state(), argv=sys.argv, **extra))


# ---------------------------------------------------------------- F1
def frames(a):
    d = dirs(a)
    log = Log(d["v4"] / "frames.jsonl", key="key")
    gen = None
    for p in pairs(a):
        good = []
        for t in range(2):
            key = f"{p['pair_id']}|t{t}"
            r = log.rec.get(key)
            if r is None:
                gen = gen or generator(a)
                pr = guard(e7.prompt("f1_frames", w_a=p["w_a"], g_a=p["gloss_a"]), p["w_p"], p["gloss_p"])
                seed = stable_seed("e7", a.split, "F1", p["pair_id"], t)
                raw = gen.chat(pr, seed=seed, system=None, **F1_DECODE)
                ok, bad = e7.parse_frames(raw, p["w_a"], p["w_p"])
                r = dict(key=key, pair_id=p["pair_id"], t=t, seed=seed, raw=raw, valid=ok, rejected=bad)
                log.add(r)
            good = frame_list(log, p)
            if len(good) >= e7.MIN_FRAMES_RETRY:
                break
        print(f"{p['pair_id']} {p['w_a']}: 구절 {len(good)}개", flush=True)
    config(a, d["v4"], "frames", generator=(gen.info if gen else None), decode=F1_DECODE)


def frame_list(log, p) -> list[str]:
    """F1 유효 구절. 기록의 원문(raw)을 지금의 parse_frames로 다시 읽는다(기록의 valid는 쓰지 않는다: 2026-12-08에 파서가
    {"phrases": [...]} 꼴을 읽지 못해 고쳤다). 7.2대로 t0의 유효 구절이 6개 미만일 때만 t1을 더한다."""
    good = []
    for t in range(2):
        r = log.rec.get(f"{p['pair_id']}|t{t}")
        if r is None:
            break
        ok, _ = e7.parse_frames(r["raw"], p["w_a"], p["w_p"])
        good += [f for f in ok if f.lower() not in {g.lower() for g in good}]
        if len(good) >= e7.MIN_FRAMES_RETRY:
            break
    return good


def valid_frames(d, p) -> list[str]:
    return frame_list(Log(d["v4"] / "frames.jsonl", key="key"), p)


# ---------------------------------------------------------------- F2
def frame_gate(a):
    from e5_score import items_to_score, score_items
    from e5v2 import pos_fits
    d = dirs(a)
    gate = json.loads((RESULTS / "pythia-1.4b" / "e5_gate" / "metrics.json").read_text(encoding="utf-8"))
    rows = []
    for p in pairs(a):
        for i, fa in enumerate(valid_frames(d, p)):
            fp, s, e = e7.swap_frame(fa, p["w_a"], p["w_p"])
            rows.append(dict(cand_id=f"{p['pair_id']}|f{i}", pair_id=p["pair_id"], frame_a=fa, frame_p=fp, start=s, end=e,
                             w_p=p["w_p"], w_a=p["w_a"], text=fp, source="F2",
                             pos_ok=bool(pos_fits(fa, p["w_a"], p.get("pos_set_p", "")))))
    F = pd.DataFrame(rows, columns=["cand_id", "pair_id", "frame_a", "frame_p", "start", "end", "w_p", "w_a", "text", "source", "pos_ok"])
    F["pos_ok"] = F.pos_ok.astype(bool)
    X = pd.DataFrame()
    if len(F):
        its = e7_items(items_to_score, F[F.pos_ok])
        if its:
            X, _, _ = score_items(its, a.listener, f"e7_{a.split}_frames_{a.gen}", d["v4"], a.device, gate["gamma"], gate["A_threshold"])
    F = F.join(X[["rank_g", "L_g", "logpi_wa_g", "A_g"]], on="cand_id") if len(X) else F.assign(rank_g=np.nan, L_g=np.nan, logpi_wa_g=np.nan, A_g=np.nan)
    F["gate_ok"] = F.pos_ok & (F.rank_g == 1) & (F.L_g > 0)  # T̂_→ = w_a, π(w_a) > π(w_p)
    F["rank_in_pair"] = F[F.gate_ok].groupby("pair_id").logpi_wa_g.rank(ascending=False, method="first")
    F["kept"] = F.gate_ok & (F.rank_in_pair <= e7.FRAMES_KEEP)
    if a.freq:
        from e0_contamination import INDEXES, count
        F["freq_olmo"] = [count(INDEXES["olmo"], x) for x in F.frame_a]
    F.drop(columns=["text", "source"]).to_csv(d["v4"] / "frames_gate.csv", index=False)
    config(a, d["v4"], "frame_gate", listener=a.listener, gamma=gate["gamma"], A_threshold=gate["A_threshold"], freq=a.freq)
    k = F.groupby("pair_id").kept.sum() if len(F) else pd.Series(dtype=int)
    print(f"구절 {len(F)}개, 품사 통과 {int(F.pos_ok.sum()) if len(F) else 0}, 관문 통과 {int(F.gate_ok.sum()) if len(F) else 0}, "
          f"남긴 구절이 있는 쌍 {int((k > 0).sum())}/{len(pairs(a))}", flush=True)


def e7_items(items_to_score, df: pd.DataFrame):
    return items_to_score(df[["cand_id", "source", "text", "start", "end", "w_p", "w_a"]])


def kept_frames(d) -> pd.DataFrame:
    F = pd.read_csv(d["v4"] / "frames_gate.csv")
    return F[F.kept.astype(bool)].sort_values(["pair_id", "rank_in_pair"])


# ---------------------------------------------------------------- F3
def scenes(a):
    d = dirs(a)
    P = {p["pair_id"]: p for p in pairs(a)}
    log = Log(d["v4"] / "scenes.jsonl", key="key")
    gen = None
    for r in kept_frames(d).itertuples():
        p = P[r.pair_id]
        for t in range(F3_TRIES):
            key = f"{r.cand_id}|t{t}"
            if key in log.rec:
                continue
            gen = gen or generator(a)
            pr = guard(e7.prompt("f3_situation", frame_p=r.frame_p, w_p=p["w_p"], g_p=p["gloss_p"]), p["w_a"], p["gloss_a"], r.frame_a)
            seed = stable_seed("e7", a.split, "F3", r.cand_id, t)
            raw = gen.chat(pr, seed=seed, system=None, **F3_DECODE)
            sc = e7.parse_scene(raw)
            why = e7.scene_reasons(sc, r.frame_p, p["w_p"], p["w_a"])
            log.add(dict(key=key, frame_id=r.cand_id, pair_id=r.pair_id, t=t, seed=seed, raw=raw, **sc, reasons=why, ok=not why))
    config(a, d["v4"], "scenes", generator=(gen.info if gen else None), decode=F3_DECODE)
    S = scene_table(d)
    poss = S[S.ok].pair_id.nunique() if len(S) else 0
    print(f"장면 {len(S)}개, 통과 {int(S.ok.sum()) if len(S) else 0}, 말장난 가능 쌍 {poss}/{len(pairs(a))}", flush=True)


def scene_table(d) -> pd.DataFrame:
    p = d["v4"] / "scenes.jsonl"
    if not p.exists():
        return pd.DataFrame(columns=["key", "frame_id", "pair_id", "t", "situation", "ok"])
    return pd.DataFrame([json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()])


def scene_dp(a):
    from lmscore import LMScorer
    d = dirs(a)
    F = kept_frames(d).set_index("cand_id")
    S = scene_table(d)
    S = S[S.ok.astype(bool)]
    sc = LMScorer(a.listener, a.device) if len(S) else None
    rows = []
    for r in S.itertuples():
        f = F.loc[r.frame_id]
        sp = e7.DpSplit("", e7.front_of(f.frame_p, int(f.start)), " " + f.frame_p[int(f.start):int(f.end)], False)
        rows.append(dict(key=r.key, frame_id=r.frame_id, **e7.delta_p(sc, sp, prev=r.situation)))
    pd.DataFrame(rows, columns=["key", "frame_id", "dp", "lp_ctx", "lp_neu", "ntok"]).to_csv(d["v4"] / "scenes_dp.csv", index=False)
    config(a, d["v4"], "scene_dp", listener=a.listener, note="8.2 미통과: 기록만 하고 거르지 않는다")
    print(f"Δ_p_frame {len(rows)}개 기록", flush=True)


# ---------------------------------------------------------------- F4·F5
def write(a):
    from e5v2 import norm_dup
    d = dirs(a)
    F = kept_frames(d).set_index("cand_id")
    S = scene_table(d)
    S = S[S.ok.astype(bool)] if len(S) else S
    log = Log(d["v4"] / "attempts.jsonl", key="key")
    gen = None
    cand_rows, cell_rows = [], []
    for p in pairs(a):
        combos = [(r.frame_id, r.key, r.situation) for r in S[S.pair_id == p["pair_id"]].itertuples()] if len(S) else []
        combos.sort(key=lambda x: (F.loc[x[0]].rank_in_pair, x[1]))
        n_frames = len({c[0] for c in combos})
        cap = PER_FRAME_CAP if n_frames >= 3 else None
        for fmt in FORMATS:
            cell = f"{p['pair_id']}:{fmt}"
            seen, passed, used, k, fails = set(), [], {}, 0, {}
            while combos and len(passed) < N_CAND and k < a.max_calls:
                avail = [c for c in combos if cap is None or used.get(c[0], 0) < cap]
                if not avail:
                    break
                fid, sid, situ = avail[k % len(avail)]
                f = F.loc[fid]
                key = f"{cell}|k{k}"
                r = log.rec.get(key)
                if r is None:
                    gen = gen or generator(a)
                    pr = guard(e7.f4_prompt(fmt, f.frame_p, situ, p["w_p"], p["gloss_p"]), p["w_a"], p["gloss_a"], f.frame_a)
                    seed = stable_seed("e7", a.split, "F4", cell, k)
                    raw = gen.chat(pr, seed=seed, system=None, **F4_DECODE)
                    out = e7.assemble(raw, fmt, f.frame_p)
                    why = e7.f5_reasons(out, fmt, f.frame_p, p["w_p"], p["w_a"], p["gloss_p"], p["gloss_a"], seen)
                    r = dict(key=key, cell=cell, pair_id=p["pair_id"], format=fmt, k=k, frame_id=fid, scene_key=sid, seed=seed,
                             raw=raw, **out, reasons=why, ok=not why)
                    log.add(r)
                k += 1
                for w in r["reasons"]:
                    fails[w] = fails.get(w, 0) + 1
                if r["ok"]:
                    seen.add(norm_dup(r["text"]))
                    used[fid] = used.get(fid, 0) + 1
                    passed.append(r)
            for n, r in enumerate(passed):
                f = F.loc[r["frame_id"]]
                surf, s, e = e7.wp_span_in_ending(r["text"], f.frame_p, p["w_p"])
                cand_rows.append(dict(cand_id=f"v4:{cell}#{n}", source="P", method="v4", cell=cell, pair_id=p["pair_id"], format=fmt,
                                      idx=n, k=r["k"], text=r["text"], pun_word=surf, start=s, end=e, frame_id=r["frame_id"],
                                      frame_a=f.frame_a, frame_p=f.frame_p, fp_start=int(f.start), scene_key=r["scene_key"],
                                      situation=S.set_index("key").situation.get(r["scene_key"]), w_p=p["w_p"], w_a=p["w_a"],
                                      added_period=r["added_period"], rule_ok=True))
            cell_rows.append(dict(cell=cell, pair_id=p["pair_id"], format=fmt, possible=bool(combos), n_frames=n_frames,
                                  cap_lifted=cap is None and bool(combos), n_cand=len(passed), n_calls=k,
                                  underfilled=len(passed) < N_CAND, generation_failed=not passed, fails=json.dumps(fails)))
        print(f"{p['pair_id']}: 구절 {n_frames}개, 칸별 후보 {[c['n_cand'] for c in cell_rows[-2:]]}", flush=True)
    cols = ["cand_id", "source", "method", "cell", "pair_id", "format", "idx", "k", "text", "pun_word", "start", "end", "frame_id",
            "frame_a", "frame_p", "fp_start", "scene_key", "situation", "w_p", "w_a", "added_period", "rule_ok"]
    pd.DataFrame(cand_rows, columns=cols).to_csv(d["v4"] / "candidates.csv", index=False)
    pd.DataFrame(cell_rows).to_csv(d["v4"] / "cells.csv", index=False)
    config(a, d["v4"], "write", generator=(gen.info if gen else None), decode=F4_DECODE, n_cand=N_CAND, max_calls=a.max_calls,
           per_frame_cap=PER_FRAME_CAP)


# ---------------------------------------------------------------- v2 대조군
def v2(a):
    from e5v2 import norm_dup
    from e5v2_generate import pun_span
    from e6_generate import run_attempt
    d = dirs(a)
    log = Log(d["v2"] / "attempts.jsonl", key="key")
    gen = None
    cand_rows, cell_rows = [], []
    for p in pairs(a):
        for fmt in FORMATS:
            c = dict(p, cell=f"{p['pair_id']}:{fmt}", format=fmt)
            seen, passed, k = set(), [], 0
            while len(passed) < N_CAND and k < a.max_calls:
                key = f"{c['cell']}|k{k}"
                r = log.rec.get(key)
                if r is None:
                    gen = gen or generator(a)
                    r = dict(run_attempt(gen, a.split, "v2", c, k, seen, 1, tag="e7", meta=True), key=key)
                    log.add(r)
                if r["final_ok"]:
                    seen.add(norm_dup(r["final_text"]))
                    passed.append(r)
                k += 1
            for n, r in enumerate(passed):
                surf, s, e = pun_span(r["final_text"], c["w_p"])
                cand_rows.append(dict(cand_id=f"v2:{c['cell']}#{n}", source="P", method="v2", cell=c["cell"], pair_id=p["pair_id"],
                                      format=fmt, idx=n, k=r["k"], text=r["final_text"], pun_word=surf, start=s, end=e,
                                      text2=r["s2"]["text"], text1=r["s1_text"], w_p=p["w_p"], w_a=p["w_a"], rule_ok=True))
            cell_rows.append(dict(cell=c["cell"], pair_id=p["pair_id"], format=fmt, n_cand=len(passed), n_calls=k,
                                  underfilled=len(passed) < N_CAND, generation_failed=not passed))
        print(f"{p['pair_id']} v2: 칸별 후보 {[c['n_cand'] for c in cell_rows[-2:]]}", flush=True)
    cols = ["cand_id", "source", "method", "cell", "pair_id", "format", "idx", "k", "text", "pun_word", "start", "end", "text2", "text1",
            "w_p", "w_a", "rule_ok"]
    pd.DataFrame(cand_rows, columns=cols).to_csv(d["v2"] / "candidates.csv", index=False)
    pd.DataFrame(cell_rows).to_csv(d["v2"] / "cells.csv", index=False)
    from e5v2 import prompt_hashes as v2_hashes
    config(a, d["v2"], "v2", generator=(gen.info if gen else None), v2_prompts_sha256=v2_hashes(), max_calls=a.max_calls,
           checks="E5 v2 + 뜻풀이 베끼기 + 메타 (7.8)")


# ---------------------------------------------------------------- F6
def score(a):
    from e5_score import items_to_score, score_items
    from lmscore import LMScorer
    d = dirs(a)
    gate = json.loads((RESULTS / "pythia-1.4b" / "e5_gate" / "metrics.json").read_text(encoding="utf-8"))
    C4 = pd.read_csv(d["v4"] / "candidates.csv")
    C2 = pd.read_csv(d["v2"] / "candidates.csv")
    C = pd.concat([C4, C2], ignore_index=True)
    C = C[C.start.notna()].copy()
    X = pd.DataFrame()
    if len(C):
        its = e7_items(items_to_score, C)
        X, _, _ = score_items(its, a.listener, f"e7_{a.split}_final_{a.gen}", d["scores"], a.device, gate["gamma"], gate["A_threshold"])
    sc = LMScorer(a.listener, a.device) if len(C) else None
    dps = []
    for r in C.itertuples():
        s, e = int(r.start), int(r.end)
        sp = e7.split_v4(r.text, s, e, r.frame_p, int(r.fp_start)) if r.method == "v4" else e7.split_e5(r.text, s, e, r.format)
        dps.append(dict(cand_id=r.cand_id, **e7.delta_p(sc, sp)))
    D = pd.DataFrame(dps, columns=["cand_id", "dp", "lp_ctx", "lp_neu", "ntok"]).set_index("cand_id")
    out = C[["cand_id", "method", "cell", "pair_id", "format"]].set_index("cand_id").join(X).join(D[["dp"]])
    out.to_csv(d["scores"] / "scores.csv")
    config(a, d["scores"], "score", listener=a.listener, gamma=gate["gamma"], A_threshold=gate["A_threshold"],
           note="관문·log F_→·S_←는 E5와 같은 설정. Δ_p는 기록만(8.2 미통과)")
    if len(out):
        print(out.groupby("method").gate.agg(["size", "mean"]).to_string())


# ---------------------------------------------------------------- 파일럿 A (9.1)
def report(a):
    from e5_select import distinct2, template_rate
    d = dirs(a)
    P = pairs(a)
    Fg = pd.read_csv(d["v4"] / "frames_gate.csv")
    S = scene_table(d)
    cells = pd.read_csv(d["v4"] / "cells.csv")
    ap_ = d["v4"] / "attempts.jsonl"
    att = [json.loads(l) for l in ap_.read_text(encoding="utf-8").splitlines() if l.strip()] if ap_.exists() else []
    C4 = pd.read_csv(d["v4"] / "candidates.csv")
    C2 = pd.read_csv(d["v2"] / "candidates.csv")
    possible = sorted(S[S.ok.astype(bool)].pair_id.unique()) if len(S) else []
    pc = cells[cells.possible.astype(bool)]
    f5_rate = float(np.mean([r["ok"] for r in att])) if att else 0.0
    crit = dict(possible_pairs=dict(value=len(possible), of=len(P), min=14, ok=len(possible) >= 14 * len(P) / 20),
                filled_cells=dict(value=float((pc.n_cand >= N_CAND).mean()) if len(pc) else 0.0, min=0.90),
                f5_pass_rate=dict(value=f5_rate, min=0.40))
    crit["filled_cells"]["ok"] = crit["filled_cells"]["value"] >= 0.90
    crit["f5_pass_rate"]["ok"] = f5_rate >= 0.40
    f1 = [json.loads(l) for l in (d["v4"] / "frames.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    from collections import Counter
    diag = dict(
        f1_rejected=dict(Counter(w for r in f1 for b in r["rejected"] for w in b["reasons"])),
        f2=dict(frames=len(Fg), pos_ok=int(Fg.pos_ok.sum()), gate_ok=int(Fg.gate_ok.sum()), kept=int(Fg.kept.sum())),
        f3=dict(scenes=len(S), ok=int(S.ok.astype(bool).sum()) if len(S) else 0,
                reasons=dict(Counter(w for rs in (S.reasons if len(S) else []) for w in rs))),
        f5_reasons=dict(Counter(w for r in att for w in r["reasons"])),
        per_pair={p["pair_id"]: dict(w_p=p["w_p"], w_a=p["w_a"], stratum=p["stratum"],
                                     frames_kept=int(Fg[Fg.pair_id == p["pair_id"]].kept.sum()),
                                     scenes_ok=int(S[(S.pair_id == p["pair_id"]) & S.ok.astype(bool)].shape[0]) if len(S) else 0,
                                     possible=p["pair_id"] in possible) for p in P},
        candidates=dict(v4=len(C4), v2=len(C2)),
        diversity={m: dict(distinct2=float(distinct2(x.text)) if len(x) else None,
                           template_rate=float(template_rate(x.text)) if len(x) else None) for m, x in (("v4", C4), ("v2", C2))},
    )
    sp = d["scores"] / "scores.csv"
    if sp.exists():
        Sc = pd.read_csv(sp)
        diag["gate_pass"] = Sc.groupby("method").gate.mean().round(3).to_dict()
    res = dict(criteria=crit, passed=all(v["ok"] for v in crit.values()), diagnostics=diag)
    (d["v4"] / "pilotA.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(json.dumps(dict(criteria=crit, passed=res["passed"]), ensure_ascii=False, indent=1, default=float))


# ---------------------------------------------------------------- 9.3b 파일럿 B 쌍 채우기
def select(a):
    """pilot의 말장난 가능 쌍 수를 세고, 모자란 만큼 pilot_extra의 가능 쌍을 뽑힌 순서대로 고른다. 생성 문장은 보지 않는다."""
    if a.split != "pilot_extra":
        sys.exit("select는 --split pilot_extra에만 쓴다")
    gen = a.gen + (f"-limit{a.limit}" if a.limit else "")

    def possible(split):
        S = scene_table({"v4": RESULTS / "e7" / split / "v4" / gen})
        return set(S[S.ok.astype(bool)].pair_id) if len(S) else set()

    base = possible("pilot")
    need = max(0, PILOT_B_PAIRS - len(base))
    pe = possible("pilot_extra")
    order = [p["pair_id"] for p in pairs(a, selected_only=False)]
    sel = [pid for pid in order if pid in pe][:need]
    res = dict(rule="9.3b: pilot의 가능 쌍 + pilot_extra의 가능 쌍을 뽑힌 순서대로, 합이 20쌍이 될 때까지",
               pilot_possible=sorted(base), need=need, extra_possible_in_order=[pid for pid in order if pid in pe],
               extra_checked=len(order), selected=sel, short_by=need - len(sel))
    (dirs(a)["v4"] / "selected.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"pilot 가능 {len(base)}쌍, 더 필요 {need}쌍, pilot_extra 가능 {len(pe)}/{len(order)}쌍 → 고름 {len(sel)}쌍"
          + (f" (모자람 {need - len(sel)})" if need > len(sel) else ""), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["frames", "frame_gate", "scenes", "scene_dp", "write", "v2", "score", "report", "select"])
    ap.add_argument("--split", default="pilot", choices=["pilot", "test", "pilot_extra"])
    ap.add_argument("--only-selected", action="store_true", help="selected.json의 쌍만 (pilot_extra의 write·v2)")
    ap.add_argument("--gen", default="olmo-2-0325-32b-instruct-4bit", help="결과 폴더 이름(생성기)")
    ap.add_argument("--backend", default="hf", choices=["hf", "ollama"])
    ap.add_argument("--model", default="allenai/OLMo-2-0325-32B-Instruct")
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--think", default=None, choices=["true", "false"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--listener", default="pythia-1.4b")
    ap.add_argument("--limit", type=int, default=None, help="앞의 쌍 몇 개만 (시험용, 폴더에 -limitN)")
    ap.add_argument("--max-calls", type=int, default=MAX_CALLS, help="칸당 F4(또는 v2 S1) 호출 상한. 시험용으로만 줄임")
    ap.add_argument("--freq", action="store_true", help="F2에서 frame_a의 infini-gram 빈도를 기록(네트워크 필요)")
    a = ap.parse_args()
    t0 = time.time()
    {"frames": frames, "frame_gate": frame_gate, "scenes": scenes, "scene_dp": scene_dp, "write": write, "v2": v2,
     "score": score, "report": report, "select": select}[a.cmd](a)
    print(f"끝: {a.cmd} ({(time.time() - t0) / 60:.1f}분)", flush=True)


if __name__ == "__main__":
    main()
