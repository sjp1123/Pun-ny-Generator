"""E8 생성 (docs/E8_DESIGN.md 1·3절): v2를 생성기만 바꿔 돌린다. 칸마다 규칙 통과 후보 10개(시도 상한 60).

v2 한 번의 시도는 e6_generate.run_attempt(E5 본 실행 설정 + 뜻풀이 베끼기 검사)에 메타 검사를 더한 것이다(E7 v2 대조군과 같다).
시드는 stable_seed("e8", split, "v2", 단계, 칸, k, …)라서 두 생성기가 같은 시드 규칙을 쓴다.
  --split pilot  e8/samples.json의 pilot 20쌍
  --split test   e7/samples.json의 test 40쌍 (본 실행, 파일럿을 통과할 때만)

사용 (GPU):
  python -X utf8 experiments/e8_generate.py --split pilot --model allenai/OLMo-2-0325-32B-Instruct --load-4bit
  python -X utf8 experiments/e8_generate.py --split pilot --model Qwen/Qwen2.5-32B-Instruct --load-4bit --double-quant
  (CPU 시험) --backend ollama --model qwen3.5:4b --think false --limit 2 --max-calls 4
출력: results/e8/<split>/<생성기>[-4bit][-dq][-limitN]/ attempts.jsonl, candidates.csv, cells.csv, config.json
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd

from data import RESULTS
from e5_gen import Generator, tag_of
from e5_generate import Log
from e5v2 import norm_dup, prompt_hashes
from e5v2_generate import pun_span
from e6_generate import run_attempt
from rules import SEED, dump, git_state

ROOT = Path(__file__).resolve().parents[1]
FORMATS = ("riddle", "oneliner")
N_CAND, MAX_CALLS = 10, 60
SOURCES = dict(pilot=(ROOT / "e8" / "samples.json", "pilot"), test=(ROOT / "e7" / "samples.json", "test"),
               e10=(ROOT / "e10" / "samples.json", "confirm"))  # e10: E10 판정기 확인 A/B용 OLMo v2 후보
OUT_DIRS = dict(e10=RESULTS / "e10" / "confirm")  # 그 밖의 split은 results/e8/<split>/


def pairs(a) -> list[dict]:
    f, key = SOURCES[a.split]
    ps = json.loads(f.read_text(encoding="utf-8"))[key]
    return ps[: a.limit] if a.limit else ps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="pilot", choices=list(SOURCES))
    ap.add_argument("--backend", default="hf", choices=["hf", "ollama"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--double-quant", action="store_true", help="NF4 양자화 상수도 8비트로 (Qwen2.5-32B를 20GB GPU에 올릴 때, 폴더에 -dq)")
    ap.add_argument("--think", default=None, choices=["true", "false"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--limit", type=int, default=None, help="앞의 쌍 몇 개만 (시험용, 폴더에 -limitN)")
    ap.add_argument("--max-calls", type=int, default=MAX_CALLS, help="칸당 시도 상한. 시험용으로만 줄임")
    a = ap.parse_args()
    tag = (tag_of(a.model) + ("-4bit" if a.load_4bit else "") + ("-dq" if a.double_quant else "")
           + (f"-limit{a.limit}" if a.limit else ""))
    out = OUT_DIRS.get(a.split, RESULTS / "e8" / a.split) / tag
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out / "attempts.jsonl", key="key")
    gen = None
    t0 = time.time()
    cand_rows, cell_rows = [], []
    for p in pairs(a):
        for fmt in FORMATS:
            c = dict(p, cell=f"{p['pair_id']}:{fmt}", format=fmt)
            seen, passed, k = set(), [], 0
            while len(passed) < N_CAND and k < a.max_calls:
                key = f"{c['cell']}|k{k}"
                r = log.rec.get(key)
                if r is None:
                    gen = gen or Generator(a.backend, a.model, a.device, think=None if a.think is None else a.think == "true",
                                           load_4bit=a.load_4bit, double_quant=a.double_quant)
                    r = dict(run_attempt(gen, a.split, "v2", c, k, seen, 1, tag="e8", meta=True), key=key)
                    log.add(r)
                if r["final_ok"]:
                    seen.add(norm_dup(r["final_text"]))
                    passed.append(r)
                k += 1
            for n, r in enumerate(passed):
                surf, s, e = pun_span(r["final_text"], c["w_p"])
                cand_rows.append(dict(cand_id=f"{tag}:{c['cell']}#{n}", source="P", gen=tag, cell=c["cell"], pair_id=p["pair_id"],
                                      format=fmt, idx=n, k=r["k"], text=r["final_text"], pun_word=surf, start=s, end=e,
                                      text2=r["s2"]["text"], text1=r["s1_text"], w_p=p["w_p"], w_a=p["w_a"], rule_ok=True))
            fails = pd.Series([log.rec[f"{c['cell']}|k{j}"]["fail_stage"] for j in range(k)]).value_counts().to_dict()
            cell_rows.append(dict(cell=c["cell"], pair_id=p["pair_id"], format=fmt, n_cand=len(passed), n_calls=k,
                                  underfilled=len(passed) < N_CAND, generation_failed=not passed,
                                  **{f"fail_{s}": int(fails.get(s, 0)) for s in ("S1", "S3", "final")}))
        print(f"{p['pair_id']} {p['w_p']}→{p['w_a']}: 칸별 후보 {[c['n_cand'] for c in cell_rows[-2:]]}  "
              f"{(time.time() - t0) / 60:.1f}분", flush=True)
    cols = ["cand_id", "source", "gen", "cell", "pair_id", "format", "idx", "k", "text", "pun_word", "start", "end", "text2", "text1",
            "w_p", "w_a", "rule_ok"]
    pd.DataFrame(cand_rows, columns=cols).to_csv(out / "candidates.csv", index=False)
    cs = pd.DataFrame(cell_rows)
    cs.to_csv(out / "cells.csv", index=False)
    f, key = SOURCES[a.split]
    if gen is None and (out / "config.json").exists():  # 모두 기록에서 읽은 재실행이면 처음 실행의 기록을 남겨 둔다
        print("모든 시도를 기록에서 읽음: config.json은 처음 실행의 것을 그대로 둔다", flush=True)
        return
    dump(out / "config.json", dict(split=a.split, samples=f"{f.relative_to(ROOT).as_posix()}:{key}",
                                   samples_sha256=hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
                                   generator=(gen.info if gen else None), n_cand=N_CAND, max_calls=a.max_calls,
                                   v2_prompts_sha256=prompt_hashes(), checks="E5 v2 + 뜻풀이 베끼기 + 메타 (E7 7.8과 같음)",
                                   seed_tag="e8", seed=SEED, git=git_state(), argv=sys.argv))
    print(f"끝: {out} ({(time.time() - t0) / 60:.1f}분) 후보 {len(cand_rows)}개, 칸 {len(cs)}개 중 10개 채움 {int((cs.n_cand >= N_CAND).sum())}, "
          f"실패 단계 {cs[[x for x in cs.columns if x.startswith('fail_')]].sum().to_dict()}", flush=True)


if __name__ == "__main__":
    main()
