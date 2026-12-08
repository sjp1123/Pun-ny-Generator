"""E6 생성 (docs/E6_DESIGN.md 3절): 같은 칸에서 v2(E5 방식)와 v3(장면 먼저)로 규칙 통과 후보를 10개씩 채운다.

  v2  S1(w_a 문장) → S2(코드로 w_a를 w_p로) → S3(w_p 쪽 단어 1~4개 고치기, 힌트 = word2vec 이웃). E5 본 실행과 같다(S4 없음, S1 품사 검사)
  v3  S0(두 단어를 다 알고 두 뜻이 함께 어울리는 장면 한 줄과 w_p 쪽 단어 세 개, JSON) → S1(w_a와 장면) → S2 → S3(v2와 같은 프롬프트,
      힌트 = S0의 단어 + word2vec 이웃). S3의 고치기 상한(1~4단어)은 그대로 둔다. 파일럿 6의 S4(두 단어를 아는 다시 쓰기)가
      두 단서 중 하나를 자주 지웠기 때문이다(PREREG_E5 6.14).
  두 방식 모두 최종 규칙 검사 뒤에 뜻풀이 베끼기 검사(g_p나 g_a와 4단어 이상 연속 일치면 실패)를 더한다.
  S0의 장면에는 두 단어가 들어갈 수 없고, S3에는 장면을 주지 않는다(S3는 w_p만 안다는 v2의 원칙). 장면에 w_p나 w_a가 있거나
  w_p 쪽 단어가 모두 걸러지면 그 시도는 S0 실패다.

칸마다 시도 k = 0, 1, … (S1 최대 60회)를 규칙 통과 후보 10개가 찰 때까지. 끝난 시도는 기록에서 읽고 다시 부르지 않는다.
시드: stable_seed("e6", split, method, 단계, 칸, k, …). 2회차부터는 끝에 "r<회차>"를 붙여 새 시드로 만든다.

파일럿 회차 (docs/E6_DESIGN.md 4절)
  1  s0_scene.txt, s1_*_scene.txt
  2  S0을 "w_a를 자연스럽게 말할 상황 + w_p 쪽 작은 요소 하나"로 바꿈(s0_scene_r2.txt). 한 줄형 S1을 18단어 미만으로 줄임
     (s1_oneliner_scene_r2.txt, 코드로도 검사). 수수께끼형 S1은 1회차와 같다. v2는 바꾸지 않고 새 시드로 다시 만든다
     (연구자가 1회차 v2 문장을 알아보지 않게).
  폴더 이름 끝에 -r<회차>를 붙인다(1회차는 붙이지 않음).

사용 (GPU): python -X utf8 experiments/e6_generate.py --split pilot --method v3 --model allenai/OLMo-2-0325-32B-Instruct --load-4bit
      (CPU 시험) --backend ollama --model qwen3.5:4b --think false --limit 2 --max-s1 4
출력: results/e6/<split>/<method>/<생성기>[-4bit]/ attempts.jsonl, candidates.csv, cells.csv, config.json
"""
import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd

from data import RESULTS
from e5 import extract_json, stable_seed
from e5_gen import Generator, tag_of
from e5_generate import Log
from e5v2 import (FORMATS_V2, MAX_S1, N_CAND, S1_DECODE, S3_DECODE, S3_TRIES, final_check, lemma_of, norm_dup, pos_fits,
                  prompt_hashes, prompt_s1, prompt_s3, s1_check, s2_swap, s3_check, words)
from e5v2_generate import pun_span
from rules import dump, git_state

ROOT = Path(__file__).resolve().parents[1]
E6_DIR = ROOT / "e6"
PROMPTS = E6_DIR / "prompts"
SAMPLES = E6_DIR / "samples.json"
S0_DECODE = dict(temperature=0.9, top_p=0.95, max_new_tokens=100)
S0_NAMES = ("s0_scene", "s1_riddle_scene", "s1_oneliner_scene", "s0_scene_r2", "s1_oneliner_scene_r2")
ROUND_PROMPTS = {1: dict(s0="s0_scene", riddle="s1_riddle_scene", oneliner="s1_oneliner_scene"),
                 2: dict(s0="s0_scene_r2", riddle="s1_riddle_scene", oneliner="s1_oneliner_scene_r2")}
ONELINER_MAX_V3 = {1: None, 2: 17}  # 한 줄형 S1 문장 단어 수 상한 (2회차: 18단어 미만)
GLOSS_RUN = 4


def cells(split: str) -> list[dict]:
    pairs = json.loads(SAMPLES.read_text(encoding="utf-8"))[split]
    return [dict(p, cell=f"{p['pair_id']}:{f}", format=f) for p in pairs for f in FORMATS_V2]


def e6_prompt(name: str, **kw) -> str:
    t = (PROMPTS / f"{name}.txt").read_text(encoding="utf-8").replace("\r\n", "\n").rstrip("\n")
    return re.sub(r"\{(\w+)\}", lambda m: str(kw[m.group(1)]) if m.group(1) in kw else m.group(0), t)


def e6_prompt_hashes() -> dict:
    return {n: hashlib.sha256((PROMPTS / f"{n}.txt").read_bytes().replace(b"\r\n", b"\n").rstrip(b"\n")).hexdigest() for n in S0_NAMES}


def has_word(text: str, w: str) -> bool:
    toks = words(text or "")
    if not toks:
        return False
    lem = lemma_of(toks + [w])
    return any(t.lower() == w.lower() or lem[t.lower()] == lem[w.lower()] for t in toks)


def s0_check(raw: str, w_p: str, w_a: str) -> dict:
    obj = extract_json(raw)
    if not isinstance(obj, dict) or not isinstance(obj.get("scene"), str) or not obj["scene"].strip():
        return dict(ok=False, reasons=["s0_parse"], scene=None, p_words=[])
    scene = obj["scene"].strip()
    reasons = []
    if len(words(scene)) > 30:
        reasons.append("s0_long")
    if has_word(scene, w_p) or has_word(scene, w_a):
        reasons.append("s0_names_word")
    pw = [str(x).strip() for x in (obj.get("p_words") or []) if isinstance(x, (str, int)) and str(x).strip()]
    pw = [x for x in pw if len(words(x)) <= 2 and not has_word(x, w_p) and not has_word(x, w_a)]
    if not pw:
        reasons.append("s0_no_words")
    return dict(ok=not reasons, reasons=reasons, scene=scene, p_words=pw[:3])


def gloss_copy(text: str, *glosses) -> bool:
    t = " " + " ".join(w.lower() for w in words(text)) + " "
    for g in glosses:
        g = [w.lower() for w in words(g or "")]
        for i in range(len(g) - GLOSS_RUN + 1):
            if " " + " ".join(g[i:i + GLOSS_RUN]) + " " in t:
                return True
    return False


def run_attempt(gen, split, method, c, k, seen, rnd: int = 1, tag: str = "e6", meta: bool = False) -> dict:
    """tag: 시드 이름 앞부분(E7의 v2 대조군은 "e7"). meta: 최종 검사에 메타 단어 검사를 더한다(E7 7.6). 기본값은 E6와 같다."""
    w_p, w_a, fmt = c["w_p"], c["w_a"], c["format"]
    t0 = time.time()
    rec = dict(cell=c["cell"], pair_id=c["pair_id"], format=fmt, k=k, method=method, round=rnd)
    rs = () if rnd == 1 else (f"r{rnd}",)
    pr = ROUND_PROMPTS[rnd]
    hints = list(c.get("hints") or [])
    if method == "v3":
        seed0 = stable_seed(tag, split, method, "S0", c["cell"], k, *rs)
        raw0 = gen.chat(e6_prompt(pr["s0"], w_p=w_p, g_p=c["gloss_p"], w_a=w_a, g_a=c["gloss_a"]), seed=seed0, system=None,
                        **S0_DECODE)
        ck0 = s0_check(raw0, w_p, w_a)
        rec.update(seed_s0=seed0, s0_raw=raw0, s0_ok=ck0["ok"], s0_reasons=ck0["reasons"], scene=ck0["scene"], p_words=ck0["p_words"])
        if not ck0["ok"]:
            return dict(rec, fail_stage="S0", final_ok=False, sec=round(time.time() - t0, 1))
        hints = ck0["p_words"] + [h for h in hints if h.lower() not in {x.lower() for x in ck0["p_words"]}]
        p1 = e6_prompt(pr[fmt], scene=ck0["scene"], w_a=w_a, g_a=c["gloss_a"])
    else:
        p1 = prompt_s1(c)
    seed1 = stable_seed(tag, split, method, "S1", c["cell"], k, *rs)
    raw1 = gen.chat(p1, seed=seed1, system=None, **S1_DECODE)
    ck1 = s1_check(raw1, w_a, fmt)
    if ck1["ok"] and c.get("pos_set_p") and not pos_fits(ck1["parts"]["text"], w_a, c["pos_set_p"]):
        ck1 = dict(ck1, ok=False, reasons=ck1["reasons"] + ["pos_mismatch"])
    cap = ONELINER_MAX_V3[rnd]
    if ck1["ok"] and method == "v3" and fmt == "oneliner" and cap and len(words(ck1["parts"]["text"])) > cap:
        ck1 = dict(ck1, ok=False, reasons=ck1["reasons"] + ["s1_long"])
    rec.update(seed_s1=seed1, s1_raw=raw1, s1_ok=ck1["ok"], s1_reasons=ck1["reasons"], s1_text=(ck1["parts"] or {}).get("text"))
    if not ck1["ok"]:
        return dict(rec, fail_stage="S1", final_ok=False, sec=round(time.time() - t0, 1))
    s2 = s2_swap(ck1["parts"], w_a, w_p, fmt)
    rec.update(s2_text=s2["text"], s2=s2)
    c3 = dict(c, hints=hints[:5])
    tries, ck3 = [], None
    for t in range(S3_TRIES):
        seed3 = stable_seed(tag, split, method, "S3", c["cell"], k, t, *rs)
        raw3 = gen.chat(prompt_s3(c3, s2), seed=seed3, system=None, **S3_DECODE)
        ck3 = s3_check(raw3, s2, w_p, w_a, fmt, c3["hints"])
        tries.append(dict(t=t, seed=seed3, raw=raw3, ok=ck3["ok"], reasons=ck3["reasons"], edited=ck3["edited"],
                          n_edit=ck3["n_edit"], hint_used=ck3["hint_used"], text=(ck3["parts"] or {}).get("text")))
        if ck3["ok"]:
            break
    rec.update(s3_hints=c3["hints"], s3_tries=tries, s3_ok=ck3["ok"], s3_retried=len(tries) > 1)
    if not ck3["ok"]:
        return dict(rec, fail_stage="S3", final_ok=False, sec=round(time.time() - t0, 1))
    parts = ck3["parts"]
    rec.update(s3_text=parts["text"], edited=ck3["edited"], n_edit=ck3["n_edit"], hint_used=ck3["hint_used"])
    reasons = final_check(parts["text"], w_p, w_a, fmt, parts, seen)
    if not reasons and gloss_copy(parts["text"], c["gloss_p"], c["gloss_a"]):
        reasons = ["gloss_copy"]
    if not reasons and meta:
        from e7 import META_RE
        if META_RE.search(parts["text"]):
            reasons = ["meta"]
    rec.update(final_text=parts["text"], final_reasons=reasons, final_ok=not reasons,
               fail_stage="final" if reasons else None, sec=round(time.time() - t0, 1))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="pilot", choices=["pilot", "test"])
    ap.add_argument("--method", required=True, choices=["v2", "v3"])
    ap.add_argument("--backend", default="hf", choices=["hf", "ollama"])
    ap.add_argument("--model", default="allenai/OLMo-2-0325-32B-Instruct")
    ap.add_argument("--device", default=None)
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--think", default=None, choices=["true", "false"])
    ap.add_argument("--limit", type=int, default=None, help="앞의 칸 몇 개만 (시험용, 폴더에 -limitN)")
    ap.add_argument("--max-s1", type=int, default=MAX_S1, help="칸당 S1 최대 횟수 (시험용으로만 줄임)")
    ap.add_argument("--round", type=int, default=1, choices=sorted(ROUND_PROMPTS), help="파일럿 회차 (4절)")
    a = ap.parse_args()
    C = cells(a.split)[: a.limit]
    tag = (tag_of(a.model) + ("-4bit" if a.load_4bit else "") + (f"-r{a.round}" if a.round > 1 else "")
           + (f"-limit{a.limit}" if a.limit else ""))
    out = RESULTS / "e6" / a.split / a.method / tag
    out.mkdir(parents=True, exist_ok=True)
    gen = Generator(a.backend, a.model, a.device, think=None if a.think is None else a.think == "true", load_4bit=a.load_4bit)
    dump(out / "config.json", dict(
        split=a.split, method=a.method, round=a.round, round_prompts=ROUND_PROMPTS[a.round] if a.method == "v3" else None,
        oneliner_max_v3=ONELINER_MAX_V3[a.round] if a.method == "v3" else None,
        generator=gen.info, n_cells=len(C), limit=a.limit, n_cand=N_CAND, max_s1=a.max_s1,
        s0_decode=S0_DECODE if a.method == "v3" else None, s1_decode=S1_DECODE, s3_decode=S3_DECODE, s3_tries=S3_TRIES,
        s1_pos_check=True, gloss_copy_run=GLOSS_RUN, prompts_sha256=dict(v2=prompt_hashes(), e6=e6_prompt_hashes()),
        samples_sha256=hashlib.sha256(SAMPLES.read_bytes().replace(b"\r\n", b"\n")).hexdigest(), git=git_state(), argv=sys.argv))
    att = Log(out / "attempts.jsonl", key="key")
    t0 = time.time()
    cand_rows, cell_rows = [], []
    for i, c in enumerate(C):
        seen, passed, k = set(), [], 0
        while len(passed) < N_CAND and k < a.max_s1:
            key = f"{c['cell']}|k{k}"
            rec = att.rec.get(key)
            if rec is None:
                rec = dict(run_attempt(gen, a.split, a.method, c, k, seen, a.round), key=key)
                att.add(rec)
            if rec["final_ok"]:
                seen.add(norm_dup(rec["final_text"]))
                passed.append(rec)
            k += 1
        for n, rec in enumerate(passed):
            surf, s, e = pun_span(rec["final_text"], c["w_p"])
            cand_rows.append(dict(cand_id=f"{a.method}:{c['cell']}#{n}", source="P", method=a.method, cell=c["cell"],
                                  pair_id=c["pair_id"], format=c["format"], idx=n, k=rec["k"], text=rec["final_text"],
                                  pun_word=surf, start=s, end=e, text2=rec["s2"]["text"], text1=rec["s1_text"],
                                  scene=rec.get("scene"), p_words=" | ".join(rec.get("p_words") or []), w_p=c["w_p"], w_a=c["w_a"],
                                  n_edit=rec["n_edit"], edited=" ".join(rec["edited"]), hint_used=rec["hint_used"], rule_ok=True))
        fails = pd.Series([att.rec[f"{c['cell']}|k{j}"]["fail_stage"] for j in range(k)]).value_counts().to_dict()
        cell_rows.append(dict(cell=c["cell"], pair_id=c["pair_id"], format=c["format"], n_cand=len(passed), n_attempts=k,
                              underfilled=len(passed) < N_CAND, generation_failed=not passed,
                              **{f"fail_{s}": int(fails.get(s, 0)) for s in ("S0", "S1", "S3", "final")}))
        print(f"[{i + 1}/{len(C)}] {c['cell']}  후보 {len(passed)}개 / 시도 {k}회  {(time.time() - t0) / 60:.1f}분", flush=True)
    cols = ["cand_id", "source", "method", "cell", "pair_id", "format", "idx", "k", "text", "pun_word", "start", "end", "text2",
            "text1", "scene", "p_words", "w_p", "w_a", "n_edit", "edited", "hint_used", "rule_ok"]
    pd.DataFrame(cand_rows, columns=cols).to_csv(out / "candidates.csv", index=False)
    cs = pd.DataFrame(cell_rows)
    cs.to_csv(out / "cells.csv", index=False)
    print(f"끝: {out}  ({(time.time() - t0) / 60:.1f}분)  후보 {len(cand_rows)}개, 칸당 시도 중앙값 {cs.n_attempts.median():.0f}, "
          f"underfilled {int(cs.underfilled.sum())}/{len(cs)}, 실패 단계 합계 "
          f"{cs[[c for c in cs.columns if c.startswith('fail_')]].sum().to_dict()}")


if __name__ == "__main__":
    main()
