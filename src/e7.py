"""E7 (docs/E7_DESIGN.md): 생성 v4 "접점 먼저". 이 파일은 지금 Δ_p(7.7)만 담는다. F0~F5는 뒤에 더한다.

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
