"""E7 (docs/E7_DESIGN.md): 생성 v4 "접점 먼저". Δ_p(7.7), F0 접사 규칙, F1~F5의 파싱·검사, 프롬프트 렌더링.

Δ_p = log P_LM(w_p | 앞글, 구절 앞쪽) − log P_LM(w_p | 중립문, 구절 앞쪽)
  - P_LM: Pythia-1.4B-deduped의 언어 모델 확률(청자 π가 아님). w_p가 여러 토큰이면 로그 확률을 더한다.
  - 구절 앞쪽: 구절에서 w_p 앞에 오는 글. 앞글: 구절 앞의 모든 글. 중립문: "This is a sentence."
  - 두 경우 모두 "{앞글 또는 중립문} {구절 앞쪽}" 바로 뒤에 오는 w_p 토큰만 잰다(구절의 다른 단어와 뒤 문장부호는 재지 않음).
  - w_p가 앞 글자에 붙어 있으면(예: 따옴표 '[[bone]]) 붙은 글자는 구절 앞쪽 끝에 두고 w_p는 앞 공백 없이 잰다.
E5 자료(8.2)에서 구절은 v2의 보호 구간이다: 수수께끼형은 답 전체, 한 줄형은 w_p 두 단어 앞부터 끝(e5v2.protected_from과 같은 규칙).
"""
from dataclasses import dataclass

NEUTRAL = "This is a sentence."


@dataclass(frozen=True)
class DpSplit:
    prev: str     # 앞글
    front: str    # 구절 앞쪽 (붙은 글자 포함)
    cont: str     # 잴 글: w_p 표면형 (앞 공백 포함 여부는 attached에 따라)
    attached: bool


def split_e5(text: str, start: int, end: int, fmt: str) -> DpSplit:
    """E5 문장(③)을 앞글 / 구절 앞쪽 / w_p로 나눈다. start·end는 w_p 표면형의 위치."""
    surface = text[start:end]
    head = text[:start]
    attached = bool(head) and not head[-1].isspace()
    if fmt == "riddle":
        q = head.rfind("?")
        if q >= 0:
            prev, front = head[: q + 1].strip(), head[q + 1:].strip() if not attached else head[q + 1:].lstrip()
            return DpSplit(prev, front, surface if attached else " " + surface, attached)
    toks = head.split()
    n = len(toks) - (1 if attached else 0)          # w_p 앞에 온전히 있는 단어 수
    cut = max(0, n - 2)                             # 보호 구간: w_p 두 단어 앞부터
    prev = " ".join(toks[:cut])
    front = " ".join(toks[cut:])                    # 붙은 글자가 있으면 마지막 토큰이 그것
    return DpSplit(prev, front, surface if attached else " " + surface, attached)


def dp_contexts(sp: DpSplit, prev: str | None = None) -> tuple[str, str]:
    """(앞글 조건 접두부, 중립문 조건 접두부). prev를 주면 앞글 대신 쓴다(F3의 장면)."""
    p = sp.prev if prev is None else prev
    join = lambda a, b: (a + " " + b).strip() if b else a.strip()
    return join(p, sp.front), join(NEUTRAL, sp.front)


def delta_p(scorer, sp: DpSplit, prev: str | None = None) -> dict:
    """scorer는 lmscore.LMScorer. 앞글이 비면(문장이 구절뿐) None."""
    ctx, neu = dp_contexts(sp, prev)
    if not (sp.prev if prev is None else prev).strip():
        return dict(dp=None, lp_ctx=None, lp_neu=None, ntok=None)
    (lc, n1), = scorer.continuation(ctx, [sp.cont])[0]
    (ln, n2), = scorer.continuation(neu, [sp.cont])[0]
    return dict(dp=float(lc - ln), lp_ctx=float(lc), lp_neu=float(ln), ntok=int(n1))


# ================================================================ v4 생성 (7절)
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
E7_DIR = ROOT / "e7"
PROMPTS = E7_DIR / "prompts"
PROMPT_NAMES = ("f1_frames", "f3_situation", "f4_riddle", "f4_oneliner")
AFFIXES = dict(suffix=("er", "or", "y", "ly", "ed", "ing", "s"), prefix=("un", "re"))  # 7.1의 2 (연구자 확정 전 기본값)
META_RE = re.compile(r"\b(pun|puns|joke|jokes|wordplay)\b|sounds like", re.I)
FRAME_WORDS = (2, 6)
SCENE_MAX, Q_MAX, ONELINER_MAX = 20, 14, 18
FRAMES_KEEP, MIN_FRAMES_RETRY = 4, 6


def prompt(name: str, **kw) -> str:
    t = (PROMPTS / f"{name}.txt").read_text(encoding="utf-8").replace("\r\n", "\n").rstrip("\n")
    return re.sub(r"\{(\w+)\}", lambda m: str(kw[m.group(1)]) if m.group(1) in kw else m.group(0), t)


def prompt_hashes() -> dict:
    import hashlib
    return {n: hashlib.sha256((PROMPTS / f"{n}.txt").read_bytes().replace(b"\r\n", b"\n").rstrip(b"\n")).hexdigest()
            for n in PROMPT_NAMES}


def leaks(text: str, *forbidden: str) -> bool:
    """프롬프트에 금지된 문자열(w_a, g_a, frame_a 등)이 들어 있으면 True (11절 1, 대소문자 무시, 단어 경계)."""
    from e5v2 import exact_re
    return any(f and exact_re(f).search(text) for f in forbidden)


# ---------------------------------------------------------------- F0
def affix_derived(a: str, b: str, affixes: dict = AFFIXES) -> str | None:
    """한 단어가 다른 단어에 접사를 붙인 꼴이면 그 접사를 돌려준다(예: lay → layer는 '-er')."""
    a, b = a.lower(), b.lower()
    for x, y in ((a, b), (b, a)):
        for s in affixes["suffix"]:
            if y == x + s or (x.endswith("e") and y == x[:-1] + s) or (len(x) > 2 and y == x + x[-1] + s):
                return "-" + s
        for p in affixes["prefix"]:
            if y == p + x:
                return p + "-"
    return None


# ---------------------------------------------------------------- F1
def parse_frames(raw: str, w_a: str, w_p: str) -> tuple[list[str], list[dict]]:
    """F1 응답 → (유효 구절, 걸러진 것과 이유). 7.2의 코드 검사."""
    from e5 import extract_json
    from e5v2 import exact_re, lemma_of, words
    obj = extract_json(raw or "")
    if isinstance(obj, dict):  # OLMo-2 32B는 {"phrases": [...]}처럼 객체로 감싸 낸다 (2026-12-08 파일럿 A에서 확인)
        obj = next((v for v in obj.values() if isinstance(v, list)), None)
    items = [str(x).strip() for x in obj if isinstance(x, (str, int, float))] if isinstance(obj, list) else []
    good, bad, seen = [], [], set()
    lem_a = lemma_of([w_a])[w_a.lower()]
    for f in items:
        ws = words(f)
        others = [t for t in ws if t.lower() != w_a.lower() and lemma_of([t])[t.lower()] == lem_a]
        key = re.sub(r"\s+", " ", f.lower())
        why = []
        if not FRAME_WORDS[0] <= len(f.split()) <= FRAME_WORDS[1]:
            why.append("length")
        if len(exact_re(w_a).findall(f)) != 1:
            why.append("wa_count")
        if others:
            why.append("wa_other_form")
        if exact_re(w_p).search(f) or any(lemma_of([t])[t.lower()] == lemma_of([w_p])[w_p.lower()] for t in ws):
            why.append("wp_present")
        if key in seen:
            why.append("duplicate")
        if why:
            bad.append(dict(frame=f, reasons=why))
        else:
            seen.add(key)
            good.append(f)
    return good, bad


# ---------------------------------------------------------------- F2
def swap_frame(frame_a: str, w_a: str, w_p: str) -> tuple[str, int, int]:
    """frame_a의 w_a를 w_p로 (a/an·대소문자는 v2 S2와 같은 코드)."""
    from e5v2 import swap_in
    return swap_in(frame_a, w_a, w_p)


def front_of(frame_p: str, start: int) -> str:
    """구절 앞쪽 = frame_p에서 w_p 앞 글."""
    return frame_p[:start].strip()


# ---------------------------------------------------------------- F3
def parse_scene(raw: str) -> dict:
    from e5 import extract_json
    obj = extract_json(raw or "")
    if isinstance(obj, dict) and "possible" not in obj:  # 한 겹 더 감싼 경우
        obj = next((v for v in obj.values() if isinstance(v, dict) and "possible" in v), obj)
    if not isinstance(obj, dict) or "possible" not in obj:
        return dict(ok_parse=False, possible=None, situation="")
    pos = obj.get("possible")
    pos = pos if isinstance(pos, bool) else str(pos).strip().lower() == "true"
    return dict(ok_parse=True, possible=pos, situation=str(obj.get("situation") or "").strip())


def has_lemma(text: str, w: str) -> bool:
    from e5v2 import lemma_of, words
    ws = words(text or "")
    if not ws:
        return False
    lem = lemma_of(ws + [w])
    return any(t.lower() == w.lower() or lem[t.lower()] == lem[w.lower()] for t in ws)


def overlap_run(a: str, b: str, n: int) -> bool:
    """a와 b가 n단어 이상 연속으로 겹치는가(소문자, 단어 단위)."""
    from e5v2 import words
    x, y = [w.lower() for w in words(a)], " " + " ".join(w.lower() for w in words(b)) + " "
    return any(" " + " ".join(x[i:i + n]) + " " in y for i in range(len(x) - n + 1))


def scene_reasons(sc: dict, frame_p: str, w_p: str, w_a: str) -> list[str]:
    """7.4의 코드 검사 1·2. 3(Δ_p_frame)은 8.2가 통과하지 못해 거르지 않는다."""
    from e5v2 import words
    if not sc["ok_parse"]:
        return ["parse"]
    why = []
    if not sc["possible"]:
        why.append("not_possible")
    s = sc["situation"]
    if not s or len(words(s)) > SCENE_MAX:
        why.append("scene_length")
    if has_lemma(s, w_p) or has_lemma(s, w_a):
        why.append("scene_names_word")
    if overlap_run(frame_p, s, 3):
        why.append("scene_copies_frame")
    return why


# ---------------------------------------------------------------- F4·F5
def answer_of(frame_p: str) -> str:
    return frame_p[:1].upper() + frame_p[1:] + "."


def f4_prompt(fmt: str, frame_p: str, situation: str, w_p: str, g_p: str) -> str:
    if fmt == "riddle":
        return prompt("f4_riddle", answer=answer_of(frame_p), situation=situation, w_p=w_p, g_p=g_p)
    return prompt("f4_oneliner", frame_p=frame_p, situation=situation, w_p=w_p, g_p=g_p)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s']", " ", (s or "").lower())).strip()


def assemble(raw: str, fmt: str, frame_p: str) -> dict:
    """F4 응답 → 최종 문장 후보. 수수께끼는 첫 줄 질문 + 코드가 붙인 답, 한 줄은 첫 줄(끝 문장부호가 없으면 마침표를 붙임)."""
    line = next((l.strip() for l in (raw or "").splitlines() if l.strip()), "")
    line = re.sub(r"^(Q:|Question:)\s*", "", line, flags=re.I).strip().strip('"“”')
    if fmt == "riddle":
        return dict(question=line, text=f"{line} {answer_of(frame_p)}", added_period=False)
    added = bool(line) and line[-1] not in ".!?"
    return dict(question=None, text=line + ("." if added else ""), added_period=added)


def f5_reasons(out: dict, fmt: str, frame_p: str, w_p: str, w_a: str, g_p: str, g_a: str, seen: set) -> list[str]:
    """7.6의 최종 규칙 검사."""
    from e5v2 import lemma_of, norm_dup, words
    text = out["text"]
    why = []
    if not text.strip():
        return ["empty"]
    if fmt == "riddle":
        q = out["question"] or ""
        if not q.endswith("?") or q.count("?") != 1:
            why.append("shape")
        if len(words(q)) > Q_MAX:
            why.append("length")
    else:
        if "?" in text:
            why.append("shape")
        if len(words(text)) > ONELINER_MAX:
            why.append("length")
    if not _norm(text).endswith(_norm(frame_p)):
        why.append("ending")
    ws = words(text)
    lem = lemma_of(ws + [w_p, w_a])
    if sum(1 for t in ws if t.lower() == w_p.lower() or lem[t.lower()] == lem[w_p.lower()]) != 1:
        why.append("wp_count")
    if any(t.lower() == w_a.lower() or lem[t.lower()] == lem[w_a.lower()] for t in ws):
        why.append("wa_present")
    if overlap_run(g_p, text, 4) or overlap_run(g_a, text, 4):
        why.append("gloss_copy")
    if META_RE.search(text):
        why.append("meta")
    if norm_dup(text) in seen:
        why.append("duplicate")
    return why


def wp_span_in_ending(text: str, frame_p: str, w_p: str):
    """최종 문장에서 끝 구절 안의 w_p 위치(표면형, 시작, 끝)."""
    from e5v2 import exact_re
    ms = list(exact_re(w_p).finditer(text))
    if not ms:
        return None, None, None
    m = ms[-1]
    return m.group(0), m.start(), m.end()


def split_v4(text: str, start: int, end: int, frame_p: str, fp_start: int) -> DpSplit:
    """v4 문장을 Δ_p용으로 나눈다: 앞글 = 끝 구절 앞의 글, 구절 앞쪽 = frame_p에서 w_p 앞."""
    head = text[:start].rstrip()
    front = front_of(frame_p, fp_start)
    if front and head.lower().endswith(front.lower()):
        cut = len(head) - len(front)
        return DpSplit(head[:cut].strip(), head[cut:], " " + text[start:end], False)  # 구절 앞쪽은 문장에 적힌 그대로(대문자 등)
    return DpSplit(head.strip(), "", " " + text[start:end], False)
