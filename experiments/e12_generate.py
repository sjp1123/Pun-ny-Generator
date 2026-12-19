"""E12 시험 문장 (docs/E12_DESIGN.md 5절): 시험 40쌍의 한 줄 농담 칸에서 v2와 v5로 규칙 통과 후보를 10개씩 채운다.

  v2  e6_generate.run_attempt(E8의 OLMo v2와 같은 설정: NF4, 뜻풀이 베끼기와 메타 검사 포함)
  v5  학습한 LoRA를 얹은 같은 모델에 한 번 묻는다. 최종 규칙은 v2와 같고 사람 문장 베끼기 검사를 더한다
칸당 시도 상한 60. 시드는 stable_seed("e12", …). 끊기면 같은 명령으로 이어 한다.
이 출력은 연구자가 평가를 끝내기 전에 열지 않는다.

사용 (GPU):
  python -X utf8 experiments/e12_generate.py --method v2
  python -X utf8 experiments/e12_generate.py --method v5
  (CPU 시험) --method v5 --model EleutherAI/pythia-160m-deduped --no-4bit --train-limit 8 --limit 2 --max-calls 4
출력: results/e12/ab/<method>[-limitN]/ attempts.jsonl, candidates.csv, cells.csv, config.json
"""
import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd

from e12 import AB_OUT, DECODE, prompt_sha, pun_prompt, v5_check
from e5 import stable_seed, write_config
from e5_gen import Generator
from e5_generate import Log
from e5v2 import norm_dup, prompt_hashes
from e5v2_generate import pun_span
from e6_generate import run_attempt

ROOT = Path(__file__).resolve().parents[1]
SAMPLES, KEY = ROOT / "e10" / "samples.json", "confirm"  # 판정기 확인용으로 뽑았지만 쓰지 않은 40쌍
N_CAND, MAX_CALLS = 10, 60


def test_pairs() -> list[dict]:
    return json.loads(SAMPLES.read_text(encoding="utf-8"))[KEY]


def attempt_v5(gen, c: dict, k: int, seen: set) -> dict:
    t0 = time.time()
    seed = stable_seed("e12", "test", "v5", c["cell"], k)
    raw = gen.chat(pun_prompt(c["w_p"], c["w_a"], c["gloss_p"], c["gloss_a"]), seed=seed, system=None, **DECODE)
    r = v5_check(raw, c["w_p"], c["w_a"], c["gloss_p"], c["gloss_a"], seen)
    return dict(cell=c["cell"], pair_id=c["pair_id"], format=c["format"], k=k, method="v5", seed=seed, raw=raw, final_text=r["text"],
                final_reasons=r["reasons"], final_ok=r["ok"], fail_stage=None if r["ok"] else "final", sec=round(time.time() - t0, 1))


def make_gen(a) -> Generator:
    dt = "float32" if a.no_4bit else "bfloat16"
    if a.method == "v2":
        return Generator("hf", a.model, a.device, dtype=dt, load_4bit=not a.no_4bit)
    from e12_train import paths
    out, ck = paths(SimpleNamespace(model=a.model, no_4bit=a.no_4bit, run=a.run, limit=a.train_limit))
    ch = out / "check.json"
    if not a.train_limit and not (ch.exists() and json.loads(ch.read_text(encoding="utf-8"))["passed"]):
        raise SystemExit("고장 점검(e12_train.py check)을 통과한 뒤에만 시험 문장을 만든다")
    return Generator("hf", a.model, a.device, dtype=dt, load_4bit=not a.no_4bit, double_quant=not a.no_4bit, adapter=str(ck / "final"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["v2", "v5"])
    ap.add_argument("--model", default="allenai/OLMo-2-0325-32B-Instruct", help="v5는 학습한 기본 모델과 같아야 한다")
    ap.add_argument("--run", type=int, default=1, choices=[1, 2], help="v5: 쓸 학습 회차")
    ap.add_argument("--no-4bit", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--limit", type=int, default=None, help="시험용: 앞의 쌍 몇 개만 (폴더에 -limitN)")
    ap.add_argument("--train-limit", type=int, default=None, help="시험용: e12_train을 --limit N으로 돌린 가중치를 쓴다")
    ap.add_argument("--max-calls", type=int, default=MAX_CALLS)
    a = ap.parse_args()
    if a.train_limit and not a.limit:
        ap.error("--train-limit은 --limit과 함께 시험할 때만 쓴다")
    out = AB_OUT / (a.method + (f"-limit{a.limit}" if a.limit else ""))
    out.mkdir(parents=True, exist_ok=True)
    log, gen, t0 = Log(out / "attempts.jsonl", key="key"), None, time.time()
    cand, cells = [], []
    ps = test_pairs()
    for p in ps[: a.limit] if a.limit else ps:
        c = dict(p, cell=f"{p['pair_id']}:oneliner", format="oneliner")
        seen, passed, k = set(), [], 0
        while len(passed) < N_CAND and k < a.max_calls:
            key = f"{c['cell']}|k{k}"
            r = log.rec.get(key)
            if r is None:
                gen = gen or make_gen(a)
                r = run_attempt(gen, "test", "v2", c, k, seen, 1, tag="e12", meta=True) if a.method == "v2" else attempt_v5(gen, c, k, seen)
                r = dict(r, key=key)
                log.add(r)
            if r["final_ok"]:
                seen.add(norm_dup(r["final_text"]))
                passed.append(r)
            k += 1
        for n, r in enumerate(passed):
            surf, s, e = pun_span(r["final_text"], c["w_p"])
            cand.append(dict(cand_id=f"{a.method}:{c['cell']}#{n}", method=a.method, cell=c["cell"], pair_id=p["pair_id"], format="oneliner", idx=n,
                             k=r["k"], text=r["final_text"], pun_word=surf, start=s, end=e, w_p=p["w_p"], w_a=p["w_a"]))
        stages = pd.Series([log.rec[f"{c['cell']}|k{j}"]["fail_stage"] for j in range(k)]).value_counts().to_dict()
        cells.append(dict(cell=c["cell"], pair_id=p["pair_id"], n_cand=len(passed), n_calls=k, **{f"fail_{s}": int(stages.get(s, 0)) for s in ("S1", "S3", "final")}))
        print(f"{p['pair_id']}: 후보 {len(passed)}개, 시도 {k}번  {(time.time() - t0) / 60:.1f}분", flush=True)  # 문장은 찍지 않는다(연구자가 평가 전)
    cols = ["cand_id", "method", "cell", "pair_id", "format", "idx", "k", "text", "pun_word", "start", "end", "w_p", "w_a"]
    pd.DataFrame(cand, columns=cols).to_csv(out / "candidates.csv", index=False)
    cs = pd.DataFrame(cells)
    cs.to_csv(out / "cells.csv", index=False)
    if gen is not None or not (out / "config.json").exists():  # 모두 기록에서 읽은 재실행이면 처음 실행의 기록을 남겨 둔다
        write_config(out, dict(method=a.method, samples=f"{SAMPLES.relative_to(ROOT).as_posix()}:{KEY}", generator=gen.info if gen else None,
                               n_cand=N_CAND, max_calls=a.max_calls, decode=DECODE if a.method == "v5" else "v2 (E5)",
                               prompt_sha256=prompt_sha() if a.method == "v5" else prompt_hashes(), run=a.run if a.method == "v5" else None))
    print(f"끝: {out} 후보 {len(cand)}개, 칸 {len(cs)}개 중 10개 채움 {int((cs.n_cand >= N_CAND).sum())}, 2개 미만 {int((cs.n_cand < 2).sum())}")


if __name__ == "__main__":
    main()
