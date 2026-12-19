"""E5 생성기 백엔드. 같은 프롬프트(system + user 한 턴)를 두 방식으로 돌린다.

- hf: transformers (GPU 주 실행). 예: allenai/OLMo-2-1124-7B-Instruct, bf16
- ollama: 로컬 Ollama 서버 (CPU 시험용, 양자화 모델). 예: olmo2:7b, ministral-3:8b

호출마다 시드를 정해 넘기므로 같은 백엔드·모델·시드면 같은 출력이 나온다(GPU 비결정성 범위 안에서).
온도 0이면 탐욕 해독(판정용).
"""
import re

from e5 import SYSTEM


def tag_of(model: str) -> str:
    """결과 폴더 이름: allenai/OLMo-2-1124-7B-Instruct → olmo-2-1124-7b-instruct, olmo2:7b → olmo2-7b"""
    return re.sub(r"[^a-z0-9.]+", "-", model.split("/")[-1].lower()).strip("-")


def hf_revision(name: str, model=None) -> str | None:
    """Hugging Face 가중치 커밋 해시. transformers 5에서는 config._commit_hash가 비어 있어서 내려받은 스냅샷 폴더 이름으로 찾는다."""
    rev = getattr(getattr(model, "config", None), "_commit_hash", None)
    if rev:
        return rev
    from pathlib import Path
    src = getattr(getattr(model, "config", None), "_name_or_path", "") or ""
    if Path(src).parent.name == "snapshots":  # 스냅샷 폴더에서 불러왔으면 그 이름이 해시
        return Path(src).name
    try:
        from huggingface_hub import try_to_load_from_cache
        p = try_to_load_from_cache(name, "config.json")
        if isinstance(p, str):
            return Path(p).parent.name
    except Exception:
        pass
    try:
        from huggingface_hub import snapshot_download
        return Path(snapshot_download(name, local_files_only=True)).name
    except Exception:
        return None


def option_prob_from_top(top, first: str, second: str) -> dict:
    """첫 토큰 상위 후보 [(토큰, 로그 확률), ...]에서 두 선택지 중 첫째의 확률을 낸다. 대소문자·앞뒤 공백·문장 부호가 다른 변형을 합친다.
    p = P(첫째 변형) / (P(첫째 변형) + P(둘째 변형)). 둘 다 없으면 nan. mass는 두 선택지 변형 확률의 합.
    lp1, lp2: 각 선택지 변형 확률 합의 로그(없으면 None). floor: 상위 후보 중 가장 낮은 로그 확률(빠진 선택지의 상한)."""
    import math
    x = y = 0.0
    for tok, lp in top:
        w = re.sub(r"[^a-z]", "", str(tok).lower())
        if w == first:
            x += math.exp(lp)
        elif w == second:
            y += math.exp(lp)
    best = max(top, key=lambda t: t[1])[0] if top else None
    return dict(p=x / (x + y) if x + y > 0 else float("nan"), mass=x + y, top=best,
                lp1=math.log(x) if x > 0 else None, lp2=math.log(y) if y > 0 else None,
                floor=min(t[1] for t in top) if top else None)


def yes_prob_from_top(top) -> dict:
    """E9: P(yes) = P(yes 변형) / (P(yes 변형) + P(no 변형))."""
    r = option_prob_from_top(top, "yes", "no")
    return dict(p_yes=r["p"], mass=r["mass"], top=r["top"])


def ensure_chat_template(tok):
    """대화 서식이 없는 기본 모델(CPU 시험용 Pythia)에만 가장 단순한 서식을 넣는다. 서식이 있으면 건드리지 않는다."""
    if getattr(tok, "chat_template", None) is None:
        tok.chat_template = "{% for m in messages %}{{ m['content'] }}\n{% endfor %}"
    return tok


class Generator:
    def __init__(self, backend: str, model: str, device: str | None = None, dtype: str = "bfloat16",
                 host: str = "http://localhost:11434", think: bool | None = None, load_4bit: bool = False,
                 double_quant: bool = False, adapter: str | None = None):
        """adapter: 학습한 LoRA 가중치 폴더(E12, hf만). 주지 않으면 기본 모델 그대로다."""
        self.backend, self.model_name, self.host, self.think = backend, model, host, think
        self.info = dict(backend=backend, model=model)
        self.last_thinking = None
        if backend == "hf":
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self.torch = torch
            self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
            self.tok = ensure_chat_template(AutoTokenizer.from_pretrained(model))
            if load_4bit:  # bitsandbytes NF4, 계산은 dtype(bf16). 32B를 24~48GB GPU에 올릴 때
                from transformers import BitsAndBytesConfig
                # double_quant: 양자화 상수도 8비트로 줄인다(약 1.4GB 절약). 어휘가 큰 Qwen2.5-32B를 20GB GPU에 올릴 때(E8)
                q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                       bnb_4bit_compute_dtype=getattr(torch, dtype), bnb_4bit_use_double_quant=double_quant)
                self.model = AutoModelForCausalLM.from_pretrained(model, quantization_config=q,
                                                                  device_map={"": self.device}).eval()
            else:
                self.model = AutoModelForCausalLM.from_pretrained(model, dtype=getattr(torch, dtype)).to(self.device).eval()
            self.info.update(dtype=dtype, device=self.device, revision=hf_revision(model, self.model),
                             quantization=("bitsandbytes nf4 (4bit)" + (" + double quant" if double_quant else "")) if load_4bit else None,
                             transformers=__import__("transformers").__version__, torch=torch.__version__)
            if adapter:
                import hashlib
                from pathlib import Path

                import peft
                self.model = peft.PeftModel.from_pretrained(self.model, adapter).eval()
                f = Path(adapter) / "adapter_model.safetensors"
                self.info.update(adapter=Path(adapter).name, adapter_sha256=hashlib.sha256(f.read_bytes()).hexdigest(), peft=peft.__version__)
        elif backend == "ollama":
            if adapter:
                raise ValueError("adapter는 hf에서만 쓴다")
            import requests
            self.http = requests
            r = requests.post(f"{host}/api/show", json=dict(model=model), timeout=60).json()
            if "error" in r:  # 받지 않은 모델이면 /api/chat이 404를 낸다. 처음에 알린다
                raise RuntimeError(f"Ollama: {r['error']} (먼저 ollama pull {model})")
            self.info.update(digest=r.get("digest") or r.get("model_info", {}).get("general.file_type"),
                             details=r.get("details"),
                             ollama=requests.get(f"{host}/api/version", timeout=10).json().get("version"))
            tags = requests.get(f"{host}/api/tags", timeout=10).json().get("models", [])
            for m in tags:
                if m.get("name") == model or m.get("model") == model:
                    self.info["digest"] = m.get("digest")
        else:
            raise ValueError(backend)

    def chat(self, user: str, seed: int, temperature: float, max_new_tokens: int = 1500, system: str | None = SYSTEM,
             top_p: float = 1.0) -> str:
        """system=None이면 시스템 메시지 없이 사용자 한 턴만 보낸다(v2 단계 프롬프트)."""
        msgs = ([dict(role="system", content=system)] if system else []) + [dict(role="user", content=user)]
        if self.backend == "hf":
            torch = self.torch
            enc = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
            ids = enc["input_ids"].to(self.device)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            kw = dict(do_sample=True, temperature=temperature, top_p=top_p, top_k=0) if temperature > 0 else dict(do_sample=False)
            with torch.inference_mode():
                out = self.model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens,
                                          pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id, **kw)
            return self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        body = dict(model=self.model_name, messages=msgs, stream=False,
                    options=dict(temperature=temperature, seed=seed, num_predict=max_new_tokens, top_p=top_p, top_k=0))
        if self.think is not None:
            body["think"] = self.think
        r = self.http.post(f"{self.host}/api/chat", json=body, timeout=1800)
        if not r.ok:  # Ollama는 이유를 본문에 담는다(모델 없음, 생각 모드 미지원 등)
            raise RuntimeError(f"Ollama {r.status_code}: {r.text[:300]}")
        msg = r.json()["message"]
        self.last_thinking = msg.get("thinking")  # 생각 모드일 때만 있다
        return msg["content"]

    def first_token_top(self, user: str, system: str | None = None, k: int = 20) -> list:
        """답의 첫 토큰 상위 k개 [(토큰, 로그 확률), ...]. 생성하지 않고 첫 위치만 본다(온도 0과 같은 조건)."""
        msgs = ([dict(role="system", content=system)] if system else []) + [dict(role="user", content=user)]
        if self.backend == "hf":
            torch = self.torch
            enc = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
            ids = enc["input_ids"].to(self.device)
            with torch.inference_mode():
                logits = self.model(ids, attention_mask=torch.ones_like(ids)).logits[0, -1].float()
            lp = torch.log_softmax(logits, -1)
            v, i = lp.topk(k)
            return [(self.tok.decode([t]), float(x)) for t, x in zip(i.tolist(), v.tolist())]
        body = dict(model=self.model_name, messages=msgs, stream=False, logprobs=True, top_logprobs=k,
                    options=dict(temperature=0, seed=0, num_predict=1))
        if self.think is not None:
            body["think"] = self.think
        r = self.http.post(f"{self.host}/api/chat", json=body, timeout=1800)
        if not r.ok:  # Ollama는 이유를 본문에 담는다(모델 없음, 생각 모드 미지원 등)
            raise RuntimeError(f"Ollama {r.status_code}: {r.text[:300]}")
        lps = r.json().get("logprobs") or []
        return [(t["token"], t["logprob"]) for t in (lps[0].get("top_logprobs") or [])] if lps else []

    def yes_prob(self, user: str, system: str | None = None, k: int = 20) -> dict:
        """판정용(E9): 답의 첫 토큰에서 yes/no 확률."""
        return yes_prob_from_top(self.first_token_top(user, system, k))

    def choice_prob(self, user: str, options: tuple = ("a", "b"), system: str | None = None, k: int = 20) -> dict:
        """판정용(E10 짝 비교): 답의 첫 토큰에서 options[0]을 고를 확률 p."""
        top = self.first_token_top(user, system, k)
        return dict(option_prob_from_top(top, *options), top_k=[[t, float(lp)] for t, lp in top])
