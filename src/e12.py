"""E12 (docs/E12_DESIGN.md): 사람 말장난으로 학습한 생성기 v5의 공용 부분.

프롬프트, 학습 표 읽기, v5 최종 검사(v2와 같은 규칙 + 사람 문장 베끼기), 손실 계산, 경로.
"""
import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
E12_DIR = ROOT / "e12"
TRAIN_IDS = E12_DIR / "train_ids.csv"      # 커밋함: id, 분할, 뜻풀이 (문장은 없음)
DATA_CONFIG = E12_DIR / "data_config.json"
PROMPT = E12_DIR / "prompts" / "pun.txt"
CACHE_DIR = ROOT / "cache" / "e12"         # 커밋하지 않음: LoRA 가중치, 진 문장 (학습 자료 문장이 섞일 수 있다)
TRAIN_OUT = ROOT / "results" / "e12" / "train"
AB_OUT = ROOT / "results" / "e12" / "ab"
DECODE = dict(temperature=1.0, top_p=0.95, max_new_tokens=60)
COPY_RUN, REJECT_RUN = 6, 5                # 베끼기: 사람 문장과 이어서 겹치는 단어 수 / 진 문장 거르기
MAX_LEN = 25                               # 학습 문장 단어 수 상한


# ---------------------------------------------------------------- 프롬프트
def prompt_text() -> str:
    return PROMPT.read_text(encoding="utf-8").replace("\r\n", "\n").rstrip("\n")


def prompt_sha() -> str:
    return hashlib.sha256(prompt_text().encode("utf-8")).hexdigest()


def pun_prompt(w_p: str, w_a: str, g_p: str, g_a: str) -> str:
    kw = dict(w_p=w_p, w_a=w_a, g_p=g_p, g_a=g_a)
    return re.sub(r"\{(\w+)\}", lambda m: str(kw[m.group(1)]) if m.group(1) in kw else m.group(0), prompt_text())


def row_prompt(r: dict) -> str:
    return pun_prompt(r["w_p"], r["w_a"], r["gloss_p"], r["gloss_a"])


# ---------------------------------------------------------------- 학습 표
def clean(text: str, start: int, end: int) -> str:
    """사람 문장 손질: '' → ", w_p를 감싼 따옴표 빼기, 공백 하나로, 끝 문장부호가 없으면 마침표."""
    from e5v2 import END_RE
    head, word, tail = text[:start], text[start:end], text[end:]
    m, n = re.search(r"(''|[\"'`“‘])$", head), re.match(r"(''|[\"'`”’])(?![A-Za-z])", tail)
    if m and n:
        head, tail = head[: m.start()], tail[n.end():]
    s = re.sub(r"\s+", " ", (head + word + tail).replace("''", '"')).strip()
    return s if END_RE.search(s) else s.rstrip(",;:- ") + "."


def table_sha(rows: list[dict]) -> str:
    keys = ("id", "split", "w_p", "w_a", "gloss_p", "gloss_a", "text")
    return hashlib.sha256("\n".join(json.dumps([r[k] for k in keys], ensure_ascii=False) for r in rows).encode("utf-8")).hexdigest()


def load_rows(split: str | None = None, check: bool = True) -> list[dict]:
    """커밋한 id 목록과 data/의 SemEval·UKP 원문으로 학습 표를 다시 만든다. 해시가 다르면 멈춘다."""
    from data import semeval_items
    T = pd.read_csv(TRAIN_IDS, keep_default_na=False)
    by = {it.id: it for it in semeval_items()}
    rows = []
    for r in T.itertuples():
        it = by[r.id]
        rows.append(dict(id=r.id, split=r.split, w_p=it.w_p, w_a=it.w_a, gloss_p=r.gloss_p, gloss_a=r.gloss_a,
                         text=clean(it.text, it.start, it.end)))
    if check:
        want = json.loads(DATA_CONFIG.read_text(encoding="utf-8"))["table_sha256"]
        if table_sha(rows) != want:
            raise SystemExit("학습 표가 커밋한 해시와 다르다(data/의 원자료나 코드가 바뀌었다)")
    return [r for r in rows if split is None or r["split"] == split]


# ---------------------------------------------------------------- 베끼기
def grams(text: str, n: int) -> set:
    from e5v2 import words
    w = [t.lower() for t in words(text)]
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def gram_index(texts, n: int = COPY_RUN) -> set:
    return set().union(*(grams(t, n) for t in texts)) if texts else set()


@lru_cache(maxsize=1)
def human_grams() -> frozenset:
    """SemEval 이형 말장난 1,098개 전체의 6단어 구간."""
    from data import semeval_items
    return frozenset(gram_index([it.text for it in semeval_items()]))


def copies(text: str, index) -> bool:
    return any(g in index for g in grams(text, COPY_RUN))


# ---------------------------------------------------------------- v5 최종 검사
def v5_check(raw: str, w_p: str, w_a: str, g_p: str, g_a: str, seen=None, index=None) -> dict:
    """v2와 같은 최종 규칙(final_check, 뜻풀이 베끼기, 메타 단어)에 사람 문장 베끼기를 더한다."""
    from e5v2 import final_check, parse_parts
    from e6_generate import gloss_copy
    from e7 import META_RE
    parts = parse_parts(raw, "oneliner")
    if parts is None:
        return dict(ok=False, reasons=["shape"], text=None)
    text = parts["text"]
    reasons = final_check(text, w_p, w_a, "oneliner", parts, seen)
    if not reasons and gloss_copy(text, g_p, g_a):
        reasons = ["gloss_copy"]
    if not reasons and META_RE.search(text):
        reasons = ["meta"]
    if not reasons and copies(text, human_grams() if index is None else index):
        reasons = ["human_copy"]
    return dict(ok=not reasons, reasons=reasons, text=text)


def keep_reject(chosen: str, rejected: str) -> bool:
    """진 문장으로 쓸 수 있는가: 비어 있지 않고 사람 문장과 5단어 이상 이어서 겹치지 않으며 같은 문장이 아니다."""
    from e5v2 import norm_dup
    return bool(norm_dup(rejected)) and norm_dup(rejected) != norm_dup(chosen) and not (grams(chosen, REJECT_RUN) & grams(rejected, REJECT_RUN))


# ---------------------------------------------------------------- 토큰과 손실
def encode(tok, user: str, answer: str, eos: bool = True) -> tuple[list[int], list[int]]:
    """(프롬프트 토큰, 답 토큰). 손실은 답 토큰에만 건다."""
    enc = tok.apply_chat_template([dict(role="user", content=user)], add_generation_prompt=True, return_dict=True)
    p = list(enc["input_ids"])
    a = list(tok(answer, add_special_tokens=False)["input_ids"]) + ([tok.eos_token_id] if eos else [])
    return p, a


def template_matches(tok) -> bool:
    """학습에 쓰는 토큰열이 모델의 대화 서식(사용자 → 답 → 끝 토큰)과 같은가. 다르면 모델이 모르는 꼴을 가르치게 된다."""
    p, a = encode(tok, "Write a pun.", "A short answer.")
    full = tok.apply_chat_template([dict(role="user", content="Write a pun."), dict(role="assistant", content="A short answer.")], return_dict=True)
    return list(full["input_ids"])[: len(p) + len(a)] == p + a


def answer_logps(model, p: list[int], a: list[int]):
    """답 토큰마다의 로그 확률(합치지 않음). 답 자리의 로짓만 계산해 메모리를 아낀다."""
    import torch
    ids = torch.tensor([p + a], device=next(model.parameters()).device)
    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, logits_to_keep=len(a) + 1).logits[0, :-1]
    return torch.log_softmax(logits.float(), -1).gather(1, ids[0, len(p):, None])[:, 0]


def dpo_weight(lc: float, lr: float, rc: float, rr: float, beta: float) -> tuple[float, float]:
    """(DPO 손실, 무게 σ(−βΔ)). Δ = (lc − rc) − (lr − rr). 손실의 기울기는 d/dlc = −β·무게, d/dlr = β·무게다."""
    import math
    d = beta * ((lc - rc) - (lr - rr))
    loss = math.log1p(math.exp(-d)) if d > -30 else -d
    return loss, 1 / (1 + math.exp(min(d, 700)))


def dpo_backward(model, chosen, rejected, rc: float, rr: float, beta: float, nll_weight: float, scale: float = 1.0) -> dict:
    """DPO + 이긴 문장의 토큰 평균 NLL의 기울기를 쌓는다. 두 문장의 계산 그래프를 동시에 들지 않으려고 하나씩 역전파한다
    (진 문장의 확률을 먼저 기울기 없이 재고, 해석적인 무게를 곱한다). 드롭아웃이 없어야 값이 맞는다."""
    import torch
    with torch.no_grad():
        lr = float(answer_logps(model, *rejected).sum())
    lp = answer_logps(model, *chosen)
    lc, nll = lp.sum(), -lp.mean()
    lcv = float(lc.detach())
    loss, w = dpo_weight(lcv, lr, rc, rr, beta)
    (scale * (-beta * w * lc + nll_weight * nll)).backward()
    out = dict(dpo=loss, nll=float(nll.detach()), margin=(lcv - rc) - (lr - rr))
    del lp, lc, nll
    (scale * beta * w * answer_logps(model, *rejected).sum()).backward()
    return out
