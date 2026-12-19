"""E12 학습 (docs/E12_DESIGN.md 2~4절): 사람 말장난으로 생성기에 LoRA를 학습시킨다. 판정기는 쓰지 않는다.

  fit     가장 긴 예로 SFT와 DPO를 20걸음씩 돌려 메모리와 걸리는 시간을 잰다. 결과는 남기지만 가중치는 버린다
  sft     1단계: 학습 말장난을 그대로 쓰게 한다. 반 회마다 검증 NLL을 재고 가장 낮은 지점을 남긴다
  sample  SFT 모델로 학습 쌍마다 4개(검증 쌍도 4개, 진단용)를 만든다 → 진 문장
  dpo     2단계: 사람 문장(이긴 쪽)과 모델 문장(진 쪽)으로 선호 학습. 1/4회마다 검증 NLL을 재고 규칙에 맞는 마지막 지점을 남긴다
  check   고른 가중치로 검증 쌍에서 10개씩 만들어 고장 점검(4절)을 한다

모두 끊기면 같은 명령으로 이어 한다. 끝난 단계는 다시 하지 않는다.
사용 (GPU):
  python -X utf8 experiments/e12_train.py fit --model allenai/OLMo-2-0325-32B-Instruct
  python -X utf8 experiments/e12_train.py sft|sample|dpo|check --model allenai/OLMo-2-0325-32B-Instruct
  (CPU 시험) --model EleutherAI/pythia-160m-deduped --no-4bit --limit 8 --epochs 2
출력: results/e12/train/<모델>/ (수치와 로그, 커밋함), cache/e12/<모델>/ (LoRA 가중치와 진 문장, 커밋하지 않음)
"""
import argparse
import hashlib
import json
import math
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

from e12 import (CACHE_DIR, DECODE, TRAIN_OUT, answer_logps, copies, dpo_backward, encode, gram_index, human_grams, keep_reject,
                 load_rows, prompt_sha, row_prompt, template_matches, v5_check)
from e5 import stable_seed, write_config
from e5_gen import Generator, tag_of
from e5_generate import Log
from rules import dump

# 3절의 설정. 실행 전에 고정했다
LORA = dict(r=16, lora_alpha=32, lora_dropout=0.05)  # 어텐션 층만. DPO에서는 드롭아웃을 끈다
SFT = dict(lr=5e-5, batch=4, epochs=5, evals_per_epoch=2)
DPO = dict(lr=1e-5, batch=4, epochs=1, evals_per_epoch=4, beta=0.1, nll_weight=1.0, val_nll_tolerance=1.10)
N_REJECT, N_CHECK, FIT_STEPS = 4, 10, 20
WARMUP, WEIGHT_DECAY, CLIP = 0.05, 0.01, 1.0
GATES = dict(rule_ok_min=0.30, train_copy_max=0.10, top_opening_max=0.20)  # 4절


# ---------------------------------------------------------------- 경로와 모델
def tag(a) -> str:
    return (tag_of(a.model) + ("" if a.no_4bit else "-4bit-dq") + (f"-r{a.run}" if a.run > 1 else "")
            + (f"-limit{a.limit}" if a.limit else ""))


def paths(a) -> tuple[Path, Path]:
    out, ck = TRAIN_OUT / tag(a), CACHE_DIR / tag(a)
    out.mkdir(parents=True, exist_ok=True)
    ck.mkdir(parents=True, exist_ok=True)
    return out, ck


def rows_of(a, split: str) -> list[dict]:
    R = load_rows(split)
    return R[: a.limit] if a.limit else R


def attention_modules(model) -> list[str]:
    names = {n.rsplit(".", 1)[-1] for n, m in model.named_modules() if "attention" in n or "attn" in n}
    for group in (("q_proj", "k_proj", "v_proj", "o_proj"), ("query_key_value",)):  # OLMo 2 / GPT-NeoX(시험용)
        if set(group) <= names:
            return list(group)
    raise ValueError(f"어텐션 층 이름을 모른다: {sorted(names)}")


def load_train_model(a, adapter: Path | None = None, dropout: float = 0.0):
    """양자화한 기본 모델 + 학습할 LoRA. 기본 모델의 나머지 층을 fp32로 올리지 않는다(32B에서는 2GB가 더 든다)."""
    from peft import LoraConfig, PeftModel, get_peft_model
    gen = Generator("hf", a.model, a.device, dtype="float32" if a.no_4bit else "bfloat16", load_4bit=not a.no_4bit, double_quant=not a.no_4bit)
    base = gen.model
    base.config.use_cache = False
    for p in base.parameters():
        p.requires_grad_(False)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(use_reentrant=False))
    base.enable_input_require_grads()
    if adapter is None:
        model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", target_modules=attention_modules(base),
                                                **dict(LORA, lora_dropout=dropout)))
    else:
        model = PeftModel.from_pretrained(base, str(adapter), is_trainable=True)
        set_dropout(model, dropout)
    return gen, model


def set_dropout(model, p: float):
    import torch
    for n, m in model.named_modules():
        if "lora_dropout" in n and isinstance(m, torch.nn.Dropout):
            m.p = p


def trainable(model) -> list:
    return [p for p in model.parameters() if p.requires_grad]


def adapter_sha(d: Path) -> str:
    return hashlib.sha256((d / "adapter_model.safetensors").read_bytes()).hexdigest()


# ---------------------------------------------------------------- 공통 학습 반복문
def lr_at(step: int, total: int, lr: float) -> float:
    w = max(1, round(WARMUP * total))
    return lr * (step + 1) / w if step < w else lr * 0.5 * (1 + math.cos(math.pi * (step - w) / max(1, total - w)))


def schedule(n: int, batch: int, epochs: int, name: str, run: int) -> list[list[int]]:
    """걸음마다의 예 번호. 회마다 고정 시드로 섞는다. 마지막 묶음은 작을 수 있다."""
    out = []
    for e in range(epochs):
        p = np.random.default_rng(stable_seed("e12", name, "order", run, e)).permutation(n).tolist()
        out += [p[i:i + batch] for i in range(0, n, batch)]
    return out


def eval_steps(n: int, batch: int, epochs: int, per_epoch: int) -> list[int]:
    """검증할 걸음(1부터 센 끝난 걸음 수). 마지막 걸음은 늘 들어간다."""
    per = math.ceil(n / batch)
    return sorted({max(1, round(per * k / per_epoch)) for k in range(1, epochs * per_epoch + 1)} | {per * epochs})


def save_adapter(model, d: Path):
    model.save_pretrained(str(d), save_embedding_layers=False)


def save_state(d: Path, model, opt, step: int, extra: dict):
    """임시 폴더에 다 쓴 뒤 이름을 바꾼다(쓰는 중에 끊겨도 앞의 상태가 남는다)."""
    import torch
    tmp = d.with_name(d.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    save_adapter(model, tmp)
    torch.save(dict(opt=opt.state_dict(), step=step, rng=torch.get_rng_state(),
                    cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None, extra=extra), tmp / "state.pt")
    old = d.with_name(d.name + ".old")
    shutil.rmtree(old, ignore_errors=True)
    if d.exists():
        d.rename(old)
    tmp.rename(d)
    shutil.rmtree(old, ignore_errors=True)


def load_state(d: Path, opt) -> tuple[int, dict]:
    import torch
    s = torch.load(d / "state.pt", map_location="cpu", weights_only=True)
    opt.load_state_dict(s["opt"])
    torch.set_rng_state(s["rng"])
    if s["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])
    return s["step"], s["extra"]


def last_state(d: Path) -> Path | None:
    """이어 할 상태 폴더. 이름을 바꾸는 사이에 끊겼으면 .old를 쓴다."""
    for x in (d, d.with_name(d.name + ".old")):
        if (x / "state.pt").exists():
            return x
    return None


def val_nll(model, V) -> float:
    """검증 문장의 토큰당 NLL(전체 토큰으로 나눔)."""
    import torch
    was = model.training
    model.eval()
    s = n = 0
    with torch.no_grad():
        for p, t in V:
            lp = answer_logps(model, p, t)
            s, n = s - float(lp.sum()), n + len(t)
    model.train(was)
    return s / n


def split_nll(model, V) -> tuple[float, float]:
    """(문장 토큰의 NLL 평균, 끝 토큰의 NLL 평균). 학습 전 값이 이상하지 않은지 fit에서 본다."""
    import torch
    was = model.training
    model.eval()
    with torch.no_grad():
        L = [-answer_logps(model, p, t).float().cpu() for p, t in V]
    model.train(was)
    return float(torch.cat([x[:-1] for x in L]).mean()), float(torch.stack([x[-1] for x in L]).mean())


def make_opt(model, lr: float):
    import torch
    return torch.optim.AdamW(trainable(model), lr=lr, weight_decay=WEIGHT_DECAY)


def opt_step(model, opt, lr: float) -> float:
    import torch
    g = float(torch.nn.utils.clip_grad_norm_(trainable(model), CLIP))
    if not math.isfinite(g):
        raise SystemExit(f"기울기가 유한하지 않다: {g}")
    for pg in opt.param_groups:
        pg["lr"] = lr
    opt.step()
    opt.zero_grad(set_to_none=True)
    return g


def sft_backward(model, batch) -> float:
    """묶음의 토큰당 NLL. 예를 하나씩 역전파해 쌓는다."""
    T = sum(len(t) for _, t in batch)
    tot = 0.0
    for p, t in batch:
        loss = -answer_logps(model, p, t).sum() / T
        loss.backward()
        tot += float(loss.detach())
    return tot


# ---------------------------------------------------------------- fit
def fit(a):
    import torch
    out, _ = paths(a)
    torch.manual_seed(stable_seed("e12", "fit"))
    try:
        res = fit_run(a)
    except torch.cuda.OutOfMemoryError as e:
        res = dict(model=a.model, ok=False, error=str(e).splitlines()[0][:200])
    dump(out / "fit.json", res)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    print("→ 이 모델로 학습한다" if res["ok"] else "→ 메모리가 모자라다. --model allenai/OLMo-2-1124-13B-Instruct로 fit부터 다시 한다")


def fit_run(a) -> dict:
    import torch
    gen, model = load_train_model(a)
    cuda = gen.device.startswith("cuda")
    E = sorted((encode(gen.tok, row_prompt(r), r["text"]) for r in rows_of(a, "train")), key=lambda e: -len(e[0]) - len(e[1]))
    n_train = len(E)
    text_nll, eos_nll = split_nll(model, [encode(gen.tok, row_prompt(r), r["text"]) for r in rows_of(a, "val")])
    res = dict(model=a.model, template_ok=template_matches(gen.tok), val_nll_text=round(text_nll, 3), val_nll_eos=round(eos_nll, 3),
               lora_params=sum(p.numel() for p in trainable(model)), longest_tokens=len(E[0][0]) + len(E[0][1]),
               longest_reject_tokens=max(len(p) for p, _ in E) + DECODE["max_new_tokens"], n_train=n_train)
    gib = lambda x: round(x / 2 ** 30, 2)
    if cuda:
        res.update(gpu_total_gib=gib(torch.cuda.get_device_properties(0).total_memory), model_gib=gib(torch.cuda.memory_allocated()))
    if not a.limit and not (res["template_ok"] and text_nll < 10 and eos_nll < 10):  # 정상이면 토큰당 한 자릿수다
        raise SystemExit(f"학습 전 값이 이상하다. 멈추고 확인한다: {res}")
    # 진 문장은 최대 max_new_tokens까지 길어진다. 가장 긴 프롬프트에 그 길이의 답을 붙여 잰다(내용은 사람 문장의 토큰을 되풀이)
    R = [(p, (t * DECODE["max_new_tokens"])[:DECODE["max_new_tokens"]]) for p, t in sorted(E, key=lambda e: -len(e[0]))]
    steps = 2 if a.limit else FIT_STEPS
    for phase in ("sft", "dpo"):
        model.train()
        opt = make_opt(model, 1e-6)
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        for s in range(steps):
            if phase == "sft":
                sft_backward(model, [E[i % n_train] for i in range(SFT["batch"])])
            else:
                for i in range(DPO["batch"]):
                    dpo_backward(model, E[i % n_train], R[i % n_train], -50.0, -50.0, DPO["beta"], DPO["nll_weight"], 1 / DPO["batch"])
            opt_step(model, opt, 1e-6)
        sec = (time.time() - t0) / steps
        res[phase] = dict(sec_per_step=round(sec, 2), peak_gib=gib(torch.cuda.max_memory_reserved()) if cuda else None)
        print(f"{phase}: 한 걸음 {sec:.1f}초, 최대 메모리 {res[phase]['peak_gib']} GiB", flush=True)
    model.eval()
    model.config.use_cache = True
    t0 = time.time()
    sample_many(gen, model, row_prompt(rows_of(a, "train")[0]), 1, N_REJECT)
    res["sample_sec"] = round(time.time() - t0, 2)
    n_val = len(rows_of(a, "val"))
    h = dict(sft=math.ceil(n_train / SFT["batch"]) * SFT["epochs"] * res["sft"]["sec_per_step"] / 3600,
             sample=(n_train + n_val) * res["sample_sec"] / 3600,
             dpo=math.ceil(n_train * N_REJECT / DPO["batch"]) * DPO["epochs"] * res["dpo"]["sec_per_step"] / 3600,
             check=n_val * math.ceil(N_CHECK / N_REJECT) * res["sample_sec"] / 3600)
    write_config(paths(a)[0] / "fit", dict(generator=gen.info, steps=steps))
    return dict(res, ok=True, hours_estimate={k: round(v, 2) for k, v in h.items()})


# ---------------------------------------------------------------- SFT
def sft(a):
    import torch
    out, ck = paths(a)
    if (out / "sft.json").exists():
        print(f"이미 끝남: {out / 'sft.json'}")
        return
    hp = dict(SFT, epochs=a.epochs or SFT["epochs"])
    torch.manual_seed(stable_seed("e12", "sft", a.run))
    last = last_state(ck / "sft_last")
    gen, model = load_train_model(a, last, LORA["lora_dropout"])
    opt = make_opt(model, hp["lr"])
    T = [encode(gen.tok, row_prompt(r), r["text"]) for r in rows_of(a, "train")]
    V = [encode(gen.tok, row_prompt(r), r["text"]) for r in rows_of(a, "val")]
    plan = schedule(len(T), hp["batch"], hp["epochs"], "sft", a.run)
    evs = set(eval_steps(len(T), hp["batch"], hp["epochs"], hp["evals_per_epoch"]))
    log = Log(out / "sft_log.jsonl", key="step")
    if last:
        step, st = load_state(last, opt)
        print(f"{step}걸음부터 이어 한다", flush=True)
    else:
        step, st = 0, dict(best=None, best_step=None, evals=[[0, val_nll(model, V)]])
        print(f"학습 전 검증 NLL {st['evals'][0][1]:.4f}", flush=True)
        write_config(out / "sft", dict(generator=gen.info, lora=LORA, sft=hp, data="e12/train_ids.csv", prompt_sha256=prompt_sha(),
                                       n_train=len(T), n_val=len(V), steps=len(plan), run=a.run, limit=a.limit))
    model.train()
    t0 = time.time()
    while step < len(plan):
        loss = sft_backward(model, [T[i] for i in plan[step]])
        lr = lr_at(step, len(plan), hp["lr"])
        g = opt_step(model, opt, lr)
        step += 1
        rec = dict(step=step, loss=round(loss, 4), lr=lr, grad_norm=round(g, 3), sec=round(time.time() - t0, 1))
        if step in evs:
            v = val_nll(model, V)
            st["evals"].append([step, v])
            rec["val_nll"] = round(v, 4)
            if st["best"] is None or v < st["best"]:
                st.update(best=v, best_step=step)
                shutil.rmtree(ck / "sft_best", ignore_errors=True)
                save_adapter(model, ck / "sft_best")
            save_state(ck / "sft_last", model, opt, step, st)
            print(f"{step}/{len(plan)}걸음 학습 {loss:.3f}, 검증 NLL {v:.4f} (가장 낮음 {st['best']:.4f} @ {st['best_step']})", flush=True)
        log.add(rec)
    dump(out / "sft.json", dict(val_nll_before=st["evals"][0][1], best_val_nll=st["best"], best_step=st["best_step"], steps=len(plan),
                                evals=st["evals"], adapter_sha256=adapter_sha(ck / "sft_best")))
    print(f"끝: 검증 NLL {st['evals'][0][1]:.4f} → {st['best']:.4f} ({st['best_step']}걸음)")


# ---------------------------------------------------------------- 진 문장
def sample_many(gen, model, user: str, seed: int, n: int) -> list[dict]:
    """같은 프롬프트에서 n개를 한 번에 뽑는다. ended: 끝 토큰까지 냈는가."""
    torch = gen.torch
    enc = gen.tok.apply_chat_template([dict(role="user", content=user)], add_generation_prompt=True, return_tensors="pt", return_dict=True)
    ids = enc["input_ids"].to(gen.device)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    with torch.inference_mode():
        o = model.generate(ids, attention_mask=torch.ones_like(ids), do_sample=True, temperature=DECODE["temperature"], top_p=DECODE["top_p"],
                           top_k=0, max_new_tokens=DECODE["max_new_tokens"], num_return_sequences=n,
                           pad_token_id=gen.tok.pad_token_id or gen.tok.eos_token_id)
    out = []
    for s in o[:, ids.shape[1]:].tolist():
        ended = gen.tok.eos_token_id in s
        out.append(dict(text=gen.tok.decode(s[: s.index(gen.tok.eos_token_id)] if ended else s, skip_special_tokens=True).strip(), ended=ended))
    return out


def sampler(a, adapter: Path) -> Generator:
    return Generator("hf", a.model, a.device, dtype="float32" if a.no_4bit else "bfloat16", load_4bit=not a.no_4bit,
                     double_quant=not a.no_4bit, adapter=str(adapter))


def sample(a):
    out, ck = paths(a)
    if not (out / "sft.json").exists():
        raise SystemExit("sft를 먼저 끝낸다")
    log = Log(ck / "samples.jsonl", key="id")
    R = rows_of(a, "train") + rows_of(a, "val")
    todo = [r for r in R if r["id"] not in log.rec]
    if todo:
        gen, t0 = sampler(a, ck / "sft_best"), time.time()
        for i, r in enumerate(todo, 1):
            log.add(dict(id=r["id"], split=r["split"],
                         samples=sample_many(gen, gen.model, row_prompt(r), stable_seed("e12", "reject", a.run, r["id"]), N_REJECT)))
            if i % 50 == 0 or i == len(todo):
                print(f"{i}/{len(todo)} {(time.time() - t0) / 60:.1f}분", flush=True)
    P = build_pairs(R, log.rec)
    S = [s for r in R for s in log.rec[r["id"]]["samples"]]
    n = Counter(p["split"] for p in P)
    dump(out / "sample.json", dict(prompts=len(R), samples=len(S), pairs=dict(n), dropped=len(S) - len(P), ended=float(np.mean([s["ended"] for s in S]))))
    print(f"문장 {len(S)}개 → 짝 {dict(n)}, 뺀 것 {len(S) - len(P)}")


def build_pairs(R: list[dict], rec: dict) -> list[dict]:
    """(사람 문장, 모델 문장) 짝. 사람 문장과 5단어 이상 겹치거나 같은 쌍에서 되풀이된 문장은 뺀다."""
    from e5v2 import norm_dup
    out = []
    for r in R:
        seen = set()
        for s in rec[r["id"]]["samples"]:
            if keep_reject(r["text"], s["text"]) and norm_dup(s["text"]) not in seen:
                seen.add(norm_dup(s["text"]))
                out.append(dict(id=r["id"], split=r["split"], prompt=row_prompt(r), chosen=r["text"], rejected=s["text"], ended=s["ended"]))
    return out


# ---------------------------------------------------------------- DPO
def pair_tokens(tok, p: dict):
    return encode(tok, p["prompt"], p["chosen"]), encode(tok, p["prompt"], p["rejected"], eos=p["ended"])


def sum_logp(model, e) -> float:
    import torch
    with torch.no_grad():
        return float(answer_logps(model, *e).sum())


def pick_step(evals: list, sft_nll: float, tol: float) -> int | None:
    """검증 NLL이 SFT의 tol배를 넘지 않은 마지막 지점. 없으면 None(SFT를 쓴다)."""
    ok = [s for s, v, *_ in evals if s > 0 and v <= sft_nll * tol]
    return max(ok) if ok else None


def dpo(a):
    import torch
    out, ck = paths(a)
    if (out / "dpo.json").exists():
        print(f"이미 끝남: {out / 'dpo.json'}")
        return
    if not (out / "sample.json").exists():
        raise SystemExit("sample을 먼저 끝낸다")
    sft_nll = json.loads((out / "sft.json").read_text(encoding="utf-8"))["best_val_nll"]
    P = build_pairs(rows_of(a, "train") + rows_of(a, "val"), Log(ck / "samples.jsonl", key="id").rec)
    torch.manual_seed(stable_seed("e12", "dpo", a.run))
    last = last_state(ck / "dpo_last")
    gen, model = load_train_model(a, ck / "sft_best", 0.0)
    model.train()
    T = [pair_tokens(gen.tok, p) for p in P if p["split"] == "train"]
    VP = [pair_tokens(gen.tok, p) for p in P if p["split"] == "val"]
    V = [encode(gen.tok, row_prompt(r), r["text"]) for r in rows_of(a, "val")]
    ref = ck / "dpo_ref.json"  # 기준(SFT) 로그 확률은 학습 전에 한 번만 잰다
    if ref.exists():
        RT, RV = json.loads(ref.read_text(encoding="utf-8"))
        assert len(RT) == len(T) and len(RV) == len(VP)
    else:
        model.eval()
        RT, RV = ([[sum_logp(model, c), sum_logp(model, r)] for c, r in X] for X in (T, VP))
        model.train()
        ref.write_text(json.dumps([RT, RV]), encoding="utf-8")
    if last:  # 이어 하기: 기본 모델은 그대로 두고 LoRA 값만 바꾼다
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        set_peft_model_state_dict(model, load_file(str(last / "adapter_model.safetensors")))
    opt = make_opt(model, DPO["lr"])
    plan = schedule(len(T), DPO["batch"], DPO["epochs"], "dpo", a.run)
    evs = set(eval_steps(len(T), DPO["batch"], DPO["epochs"], DPO["evals_per_epoch"]))
    log = Log(out / "dpo_log.jsonl", key="step")

    def evaluate():
        v = val_nll(model, V)
        model.eval()
        m = [(sum_logp(model, c) - rc) - (sum_logp(model, r) - rr) for (c, r), (rc, rr) in zip(VP, RV)]
        model.train()
        return v, float(np.mean(np.array(m) > 0)) if m else None, float(np.mean(m)) if m else None

    if last:
        step, st = load_state(last, opt)
        print(f"{step}걸음부터 이어 한다", flush=True)
    else:
        step, st = 0, dict(evals=[[0, val_nll(model, V), None, 0.0]])
        write_config(out / "dpo", dict(generator=gen.info, lora=dict(LORA, lora_dropout=0.0), dpo=DPO, pairs=dict(train=len(T), val=len(VP)),
                                       steps=len(plan), sft_val_nll=sft_nll, run=a.run, limit=a.limit))
    t0 = time.time()
    while step < len(plan):
        B = plan[step]
        R = [dpo_backward(model, *T[i], *RT[i], DPO["beta"], DPO["nll_weight"], 1 / len(B)) for i in B]
        lr = lr_at(step, len(plan), DPO["lr"])
        g = opt_step(model, opt, lr)
        step += 1
        rec = dict(step=step, lr=lr, grad_norm=round(g, 3), sec=round(time.time() - t0, 1),
                   **{k: round(float(np.mean([r[k] for r in R])), 4) for k in ("dpo", "nll", "margin")})
        if step in evs:
            v, acc, mar = evaluate()
            st["evals"].append([step, v, acc, mar])
            rec.update(val_nll=round(v, 4), val_prefers_human=acc, val_margin=mar)
            save_adapter(model, ck / f"dpo_{step}")
            save_state(ck / "dpo_last", model, opt, step, st)
            print(f"{step}/{len(plan)}걸음 DPO {rec['dpo']:.3f}, 검증 NLL {v:.4f} (SFT {sft_nll:.4f}), 검증 짝에서 사람 쪽 {acc}", flush=True)
        log.add(rec)
    s = pick_step(st["evals"], sft_nll, DPO["val_nll_tolerance"])
    src = ck / (f"dpo_{s}" if s else "sft_best")
    shutil.rmtree(ck / "final", ignore_errors=True)
    shutil.copytree(src, ck / "final")
    dump(out / "dpo.json", dict(chosen_stage="dpo" if s else "sft", chosen_step=s, sft_val_nll=sft_nll, tolerance=DPO["val_nll_tolerance"], steps=len(plan),
                                evals=[dict(step=x, val_nll=v, val_prefers_human=p, val_margin=m) for x, v, p, m in st["evals"]],
                                adapter_sha256=adapter_sha(ck / "final")))
    print(f"끝: 쓸 가중치는 {'DPO ' + str(s) + '걸음' if s else 'SFT'} → {ck / 'final'}")


# ---------------------------------------------------------------- 고장 점검
def check_metrics(T: pd.DataFrame) -> dict:
    """T: raw, ok, train_copy, opening → 4절의 세 값과 통과 여부."""
    top = T.opening.value_counts()
    m = dict(n=len(T), rule_ok=float(T.ok.mean()), train_copy=float(T.train_copy.mean()), top_opening=float(top.iloc[0] / len(T)),
             top_openings={k: int(v) for k, v in top.head(5).items()})
    crit = dict(rule_ok=m["rule_ok"] >= GATES["rule_ok_min"], train_copy=m["train_copy"] <= GATES["train_copy_max"],
                top_opening=m["top_opening"] <= GATES["top_opening_max"])
    return dict(m, gates=GATES, criteria=crit, passed=all(crit.values()))


def check(a):
    from e5v2 import norm_dup, words
    out, ck = paths(a)
    if not (out / "dpo.json").exists():
        raise SystemExit("dpo를 먼저 끝낸다")
    log = Log(ck / "check.jsonl", key="key")
    V = rows_of(a, "val")
    calls = [(r, j) for r in V for j in range(math.ceil(N_CHECK / N_REJECT))]
    todo = [(r, j) for r, j in calls if f"{r['id']}|{j}" not in log.rec]
    if todo:
        gen = sampler(a, ck / "final")
        for r, j in todo:
            log.add(dict(key=f"{r['id']}|{j}", samples=sample_many(gen, gen.model, row_prompt(r), stable_seed("e12", "check", a.run, r["id"], j), N_REJECT)))
        write_config(out / "check", dict(generator=gen.info, decode=DECODE, per_pair=N_CHECK))
    train_idx = gram_index([r["text"] for r in load_rows("train")])
    rows = []
    for r in V:
        S = [s for j in range(math.ceil(N_CHECK / N_REJECT)) for s in log.rec[f"{r['id']}|{j}"]["samples"]][:N_CHECK]
        seen = set()
        for k, s in enumerate(S):
            c = v5_check(s["text"], r["w_p"], r["w_a"], r["gloss_p"], r["gloss_a"], seen)
            if c["ok"]:
                seen.add(norm_dup(c["text"]))
            hc = copies(s["text"], human_grams())
            rows.append(dict(id=r["id"], k=k, w_p=r["w_p"], w_a=r["w_a"], ok=c["ok"], reasons="+".join(c["reasons"]),
                             train_copy=copies(s["text"], train_idx), human_copy=hc, opening=" ".join(w.lower() for w in words(s["text"])[:3]),
                             text="" if hc else s["text"]))  # 사람 문장과 겹치는 문장은 공개 저장소에 올리지 않는다
    T = pd.DataFrame(rows)
    T.to_csv(out / "check_samples.csv", index=False, encoding="utf-8")
    m = check_metrics(T)
    m.update(human_copy=float(T.human_copy.mean()), fail_reasons=Counter(T[~T.ok].reasons).most_common(8),
             cells_with_2_ok=int((T.groupby("id").ok.sum() >= 2).sum()), cells=T.id.nunique())
    dump(out / "check.json", m)
    print(json.dumps(m, ensure_ascii=False, indent=1))
    print("→ 점검 통과" if m["passed"] else "→ 점검 실패: 원인을 고쳐 한 번만 다시 학습한다(4절)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "sft", "sample", "dpo", "check"])
    ap.add_argument("--model", default="allenai/OLMo-2-0325-32B-Instruct")
    ap.add_argument("--no-4bit", action="store_true", help="양자화 없이 fp32 (CPU 시험용)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--run", type=int, default=1, choices=[1, 2], help="점검에 걸려 다시 학습할 때만 2 (폴더에 -r2)")
    ap.add_argument("--limit", type=int, default=None, help="시험용: 학습·검증의 앞 몇 개만 (폴더에 -limitN)")
    ap.add_argument("--epochs", type=int, default=None, help="시험용: SFT 반복 수")
    a = ap.parse_args()
    if a.epochs and not a.limit:
        ap.error("--epochs는 --limit과 함께 시험할 때만 쓴다")
    dict(fit=fit, sft=sft, sample=sample, dpo=dpo, check=check)[a.cmd](a)


if __name__ == "__main__":
    main()
