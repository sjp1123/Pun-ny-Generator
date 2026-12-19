# GPU에서 돌릴 것

- **A. 확인 검정 (prereg-v1)**: 끝 (2026-11-13, `results/pythia-1.4b/confirm/`).
- **B. E5 파일럿 1 (v1 단일 프롬프트)**: 끝 (2026-11-13, `results/e5/pilot/`). 생성기가 말장난을 못 만들어 v2로 고쳤다.
- **C. E5 파일럿 2 (v2 세 단계 생성)**: 끝. 이후 파일럿 3~7과 본 실행까지 끝났다(`PREREG_E5.md` 7절).
- **D. E6 채점기 판정**: 끝 (2026-12-02, 확인에서 실패, `docs/E6_DESIGN.md` 2.4).
- **E. E6 생성 파일럿 (v2 vs v3)**: 끝(두 회차 모두 통과 못 함, E6_DESIGN 4.3).
- **F. E7 Δ_p 검증**: 끝(통과 못 함, E7_DESIGN 8.2).
- **G. E7 파일럿 (v4 vs v2)**: 끝(파일럿 B 40:40, 통과 못 함, E7_DESIGN 9.3c).
- **H. E8 생성기 비교 (OLMo vs Qwen2.5-32B)**: 끝남. 파일럿에서 기준에 못 미쳐 본 실행은 없다(E8_DESIGN 9절).
- **I. E9 판정기 검증 (Gemma-3-27B, Qwen3-32B)**: 끝. 확인에서 실패했다(E9_DESIGN 10절).
- **J. E10 짝 비교 판정기 재검증**: 끝. 개발 관문을 넘지 못했다(0.664, 기준 0.70, E10_DESIGN 10절).
- **K. E12 사람 말장난 학습 (v5)**: 끝. A/B에서 v2를 넘지 못했다(32/78, E12_DESIGN 10.2절). 생성 개선은 여기서 끝내며 지금 돌릴 것은 없다.

## 0. 준비물

- NVIDIA GPU
  - A만: fp16, 메모리 8GB 이상(Colab T4로 된다)
  - B·C 7B: OLMo-2 7B Instruct bf16 → **24GB 이상**(L4, A10, A100 등). T4(16GB)는 모자란다.
  - C 32B: OLMo-2 32B Instruct bf16 → **80GB**(A100 80GB, H100). 4비트(`--load-4bit`, bitsandbytes)로는 약 20GB라
    24GB GPU에서도 돌지만 40GB 이상이 넉넉하다. 4비트로 돌리면 본 실행도 4비트로 돌려야 한다(사전 등록에 남는다).
- 이 저장소 (`git clone https://github.com/sjp1123/Pun-ny-Generator.git`)
- `gpu_bundle.zip` (깃에 없는 데이터·캐시, 약 9MB). 원래 PC의 저장소 폴더에 있다. 저장소 최상위에서 풀면
  `data/pungen`, `data/gppl/data/pl-humor-full`, `cache/*.parquet`, `cache/kao_cosines.pkl`, `cache/nltk_stub`이 생긴다.
  - 발음 후보표와 표제어 캐시가 들어 있어서 word2vec(1.7GB)과 WordNet은 필요 없다(E5 쌍 목록은 `e5/`에 고정돼 있다).
  - SemEval·UKP 원자료가 들어 있으니 공개 저장소에는 올리지 않는다.

## 1. 설치

표제어 결과가 같아야 하므로 spaCy와 영어 모델 버전을 고정한다. OLMo 2는 transformers 4.47 이상이 필요하다.

```bash
pip install "transformers>=4.47" accelerate pyarrow scikit-learn scipy wordfreq gensim "spacy==3.8.18" cmudict requests pytest choix nltk
pip install --no-deps panphon g2p_en
pip install unicodecsv munkres regex pyyaml inflect distance
pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
```

GPU용 torch 확인: `python -c "import torch; print(torch.cuda.is_available())"` → `True`.
OLMo 2·Qwen 2.5 가중치는 Hugging Face에서 처음 실행할 때 내려받는다(각 약 15GB).

## 2. A — 확인 검정 (저장소 최상위에서)

```bash
unzip gpu_bundle.zip
python -X utf8 -m pytest -q tests
python -X utf8 experiments/build_cache.py --model pythia-1.4b --dataset semeval he --device cuda
python -X utf8 experiments/build_v1_cache.py --model pythia-1.4b --dataset semeval --device cuda
python -X utf8 experiments/v1_confirm.py --model pythia-1.4b
```

- `build_cache.py`: 발음 후보 100개를 전역·국소 문맥으로 채점 → `cache/lm/pythia-1.4b/semeval_K100`, `he_K100`
  (He는 확인 검정에는 안 쓰지만 E5 관문 문턱에 쓴다)
- `build_v1_cache.py`: 읽는 순간(왼쪽 문맥) 점수와 1.4B 자신의 C_LM 후보
- 캐시 단계는 이어서 만들어지므로, 끊겨도 같은 명령을 다시 실행하면 된다. 정밀도는 fp16 기본값(`--dtype` 바꾸지 않음).
- 결과: `results/pythia-1.4b/confirm/` (`table.md`가 가설별 판정표). `config.json`의 `git.dirty`가 `false`인지 확인.

## 3. C — E5 파일럿 4 (32B만, S1 상한 60)

파일럿 2·3은 실패했다(PREREG_E5 6.4, 6.6). 파일럿 3에서 32B는 C2~C4를 넘고 C1에서 한 칸만 모자랐다. 파일럿 4는
S1 상한을 30 → 60회로 올리고(6.7) 같은 10쌍을 새 시드로 32B만 돌린다. 7B는 돌리지 않는다.

```bash
git pull
python -X utf8 -m pytest -q tests
G=olmo-2-0325-32b-instruct-4bit
python -X utf8 experiments/e5v2_generate.py --stage pilot4 --model allenai/OLMo-2-0325-32B-Instruct --load-4bit
python -X utf8 experiments/e5v2_score.py  --stage pilot4 --gen $G --model pythia-1.4b --device cuda
python -X utf8 experiments/e5v2_select.py --stage pilot4 --gen $G --model pythia-1.4b
python -X utf8 experiments/e5v2_judge.py  --stage pilot4 --gen $G --model pythia-1.4b --backend hf --judge Qwen/Qwen2.5-7B-Instruct
```

| 단계 | 하는 일 | 출력 (`results/e5/pilot4/$G/`) |
|---|---|---|
| `e5v2_generate` | 칸 20개마다 S1 → S2 → S3 → 최종 검사로 후보 10개(S1 최대 60회), B1, B0 20개, P3 고르기 | `attempts.jsonl`, `candidates.csv`, `cells.csv`, `baselines.jsonl`, `picks.csv` |
| `e5v2_score` | 후보의 ③과 ②, B1·B0·사람 말장난을 Pythia-1.4B로 채점 | `A_pythia-1.4b/scores.csv`, `candidates.jsonl` |
| `e5v2_select` | P1~P4·B0·B1·H 고르기 | `A_pythia-1.4b/selections.csv`, `selections.jsonl` |
| `e5v2_judge` | (탐색) Qwen 판정 | `A_pythia-1.4b/judge_qwen2.5-7b-instruct/` |

- 끊겨도 같은 명령을 다시 실행하면 끝난 시도부터 이어 간다. `config.json`의 `max_s1`이 60인지, `generator.revision`이 해시인지 확인해 줘.
- 끝나면 `results/e5/pilot4/`를 커밋해서 올려 줘. 보고서는 원래 PC에서
  `python -X utf8 experiments/e5v2_report.py --stage pilot4 --gens olmo-2-0325-32b-instruct-4bit`로 만든다.
- 파일럿 2·3 결과는 `results/e5/pilot2/`, `results/e5/pilot3/`에 그대로 둔다.

## 3b. D — 판정기 검증 (본 실행 전)

파일럿 4는 통과했지만(PREREG_E5 6.8) LLM 판정기가 못 미더워서, 이미 있는 사람 평가 자료로 판정기 후보를 먼저 거른다.
설계와 합격 기준은 [JUDGE_VALIDATION.md](JUDGE_VALIDATION.md). 자료는 `gpu_bundle.zip`에 이미 들어 있다(`data/pungen/MTurk_aggregate_results/`,
`data/gppl/data/pl-humor-full/results.tsv`).

```bash
git pull
python -X utf8 experiments/judge_validate.py --judge Qwen/Qwen2.5-7B-Instruct
python -X utf8 experiments/judge_validate.py --judge Qwen/Qwen2.5-14B-Instruct --load-4bit
python -X utf8 experiments/judge_validate.py --judge microsoft/phi-4 --load-4bit
python -X utf8 experiments/judge_validate.py --judge allenai/OLMo-2-0325-32B-Instruct --load-4bit
```

- 판정기 하나당 호출 약 5,900번(대부분 답이 한 단어). 끊겨도 같은 명령을 다시 실행하면 이어 간다.
- 14B와 phi-4는 새로 내려받는다(각각 약 30GB). 시간이 없으면 첫 줄(7B)과 넷째 줄(이미 받아 둔 32B)만 돌려도 된다.
- 끝날 때마다 화면에 합격 표가 나온다. 결과는 `results/judge_val/<판정기>/`(문장은 들어 있지 않고 항목 id와 답만 있다). 커밋해서 올려 줘.

## 3c. E — 파일럿 4 다시 판정 (검증한 판정기)

판정기 검증 결과([JUDGE_VALIDATION.md](JUDGE_VALIDATION.md) "결과")에 따라 LLM 판정을 phi-4(성립은 쌍을 알려 줌, 웃김은 1~5점)로 바꿨다
(PREREG_E5 6.9). 생성·채점·고르기는 다시 하지 않고 판정만 새로 한다. phi-4는 검증 때 받아 둔 것을 쓴다.

```bash
git pull
python -X utf8 experiments/e5v2_judge2.py --stage pilot4 --gen olmo-2-0325-32b-instruct-4bit
```

- 호출 약 720번(성립 460 + 웃김 260), 답이 한 단어라 몇 분이면 끝난다.
- 결과는 `results/e5/pilot4/olmo-2-0325-32b-instruct-4bit/A_pythia-1.4b/judge2_phi-4-4bit/`. 커밋해서 올려 줘.

## 3d. F — 파일럿 5 (S3 넣기만, 32B)

S3가 앞부분 단어를 바꾸며 w_a 단서를 지우는 문제(PREREG_E5 6.10)를 고쳐, S3가 단어를 넣기만 하게 했다(6.11). 같은 10쌍을 새 시드로 돌린다.

```bash
git pull
python -X utf8 -m pytest -q tests
G=olmo-2-0325-32b-instruct-4bit
python -X utf8 experiments/e5v2_generate.py --stage pilot5 --model allenai/OLMo-2-0325-32B-Instruct --load-4bit
python -X utf8 experiments/e5v2_score.py  --stage pilot5 --gen $G --model pythia-1.4b --device cuda
python -X utf8 experiments/e5v2_select.py --stage pilot5 --gen $G --model pythia-1.4b
python -X utf8 experiments/e5v2_judge2.py --stage pilot5 --gen $G
```

- 옛 판정(`e5v2_judge.py`, Qwen-7B)은 돌리지 않는다.
- 끝나면 `results/e5/pilot5/`를 커밋해서 올려 줘. 판정은 원래 PC에서 `python -X utf8 experiments/e5v2_report.py --stage pilot5 --gens $G --judge2 phi-4-4bit`.

## 3e. G — 파일럿 6 (v4 쌍, S1 품사 검사, S4 다듬기, 32B)

쌍을 다시 골랐고(대표 발음, 사람 말장난만큼 비슷한 소리, 품사) S3 뒤에 두 단어를 다 아는 S4 다듬기를 넣었다(PREREG_E5 6.13).
S1 품사 검사에 spaCy `en_core_web_sm`을 쓴다(1절에서 이미 설치).

```bash
git pull
python -X utf8 -m pytest -q tests
G=olmo-2-0325-32b-instruct-4bit
python -X utf8 experiments/e5v2_generate.py --stage pilot6 --model allenai/OLMo-2-0325-32B-Instruct --load-4bit
python -X utf8 experiments/e5v2_score.py  --stage pilot6 --gen $G --model pythia-1.4b --device cuda
python -X utf8 experiments/e5v2_select.py --stage pilot6 --gen $G --model pythia-1.4b
python -X utf8 experiments/e5v2_judge2.py --stage pilot6 --gen $G
```

- 생성은 S4 호출이 더해져 파일럿 4보다 오래 걸린다.
- 판정기는 ④·③·② 세 문장을 본다(호출 약 1,100번).
- 끝나면 `results/e5/pilot6/`를 커밋해서 올려 줘. S4 A/B 평가지는 원래 PC에서 만들어 연구자가 채운다:
  `python -X utf8 experiments/e5v2_s4_sheet.py make --stage pilot6 --gen $G`

## 3f. H — 파일럿 7 (마지막 파일럿, 본 실행 구성 그대로)

파일럿 6의 연구자 A/B에서 S4가 져서 본 실행에서 뺐다(PREREG_E5 6.14). 본 실행 구성(v4 쌍, S1 품사 검사, S3, S4 없음)을 같은 10쌍·새 시드로
한 번 더 돌린다. 이것이 마지막 파일럿이다(6.15).

```bash
git pull
python -X utf8 -m pytest -q tests
G=olmo-2-0325-32b-instruct-4bit
python -X utf8 experiments/e5v2_generate.py --stage pilot7 --model allenai/OLMo-2-0325-32B-Instruct --load-4bit
python -X utf8 experiments/e5v2_score.py  --stage pilot7 --gen $G --model pythia-1.4b --device cuda
python -X utf8 experiments/e5v2_select.py --stage pilot7 --gen $G --model pythia-1.4b
python -X utf8 experiments/e5v2_judge2.py --stage pilot7 --gen $G
```

- `config.json`의 `s4`가 false, `s1_pos_check`가 true인지 확인해 줘.
- 끝나면 `results/e5/pilot7/`를 커밋해서 올려 줘.

## 3g. I — E5 본 실행 (태그 `prereg-e5` 뒤)

사전 등록 `PREREG_E5.md`에 태그 `prereg-e5`를 달았다. 본 실행은 **태그가 가리키는 커밋 그대로** 돌린다
(config의 `git.commit`이 태그와 같고 `dirty`가 false여야 한다, 4절). 구성은 6.16에서 확정한 것: v4 본 실행 40쌍 × 2형식 = 80칸,
OLMo-2 32B NF4, S1 상한 60과 품사 검사, S3(바꾸기 허용), S4 없음, 청자 Pythia-1.4B, LLM 판정 phi-4(탐색).

```bash
git fetch --tags
git checkout prereg-e5
python -X utf8 -m pytest -q tests
G=olmo-2-0325-32b-instruct-4bit
python -X utf8 experiments/e5v2_generate.py --stage main --model allenai/OLMo-2-0325-32B-Instruct --load-4bit
python -X utf8 experiments/e5v2_score.py  --stage main --gen $G --model pythia-1.4b --device cuda
python -X utf8 experiments/e5v2_select.py --stage main --gen $G --model pythia-1.4b
python -X utf8 experiments/e5v2_judge2.py --stage main --gen $G
```

- 칸이 파일럿의 4배(80칸)라 생성이 파일럿보다 몇 배 오래 걸린다. 끊겨도 같은 명령을 다시 실행하면 이어 간다.
- `config.json`에서 `git.commit`이 태그 커밋인지, `dirty`가 false인지, `s4`가 false, `s1_pos_check`가 true인지 확인해 줘.
- 끝나면 결과를 커밋해서 올리기 전에 `git checkout master`로 돌아간다(태그 위에서 커밋하지 않는다). 결과 폴더는 `results/e5/main/`.
- **연구자(평가자)는 이 결과 파일을 열지 않는다**(PREREG_E5 3.1). 평가지는 원래 PC에서 `experiments/e5v2_human.py make`로 만든다.

## 4. (끝난 것) B — E5 파일럿 1
 (A의 캐시가 있으면 바로)

```bash
G=olmo-2-1124-7b-instruct
python -X utf8 experiments/e5_gate.py --model pythia-1.4b
python -X utf8 experiments/e5_generate.py --stage pilot --backend hf --model allenai/OLMo-2-1124-7B-Instruct
python -X utf8 experiments/e5_score.py  --stage pilot --gen $G --model pythia-1.4b --device cuda
python -X utf8 experiments/e5_select.py --stage pilot --gen $G --model pythia-1.4b
python -X utf8 experiments/e5_judge.py  --stage pilot --gen $G --model pythia-1.4b --backend hf --judge Qwen/Qwen2.5-7B-Instruct
python -X utf8 experiments/e5_novelty.py --stage pilot --gen $G --model pythia-1.4b
```

| 단계 | 하는 일 | 출력 |
|---|---|---|
| `e5_gate` | γ(SemEval dev)와 A_→ 문턱(He pun vs 오타형, 유든 J). 생성물은 안 봄 | `results/pythia-1.4b/e5_gate/` |
| `e5_generate` | 칸 20개(10쌍 × 2형식)마다 후보 10개 + B1, B0 20개, 규칙 검사, P3 고르기 | `results/e5/pilot/$G/` |
| `e5_score` | 생성물·사람 말장난마다 π_→, π_←, S_ratio, 관문, 점수 | `.../A_pythia-1.4b/scores.csv` |
| `e5_select` | P1~P4·B0·B1·H 고르기와 자동 지표 | `selections.csv`, `table.md` |
| `e5_judge` | (탐색) 다른 계열 LLM의 성공·웃김 판정 | `judge_qwen2.5-7b-instruct/` |
| `e5_novelty` | infini-gram 최장 일치·8단어 오염 표시 (인터넷 필요, 느림) | `novelty_olmo.csv` |

- 생성기와 판정기는 따로 실행되므로 GPU에 한 번에 하나만 올라간다. 모든 단계는 끊겨도 다시 실행하면 이어서 한다.
- 끝나면 `results/e5/pilot/`과 `results/pythia-1.4b/e5_gate/`를 커밋해서 올려 줘. 그걸 보고 프롬프트·관문을 한 번
  고치고 `PREREG_E5.md`를 채워 태그 `prereg-e5`를 단다.
- 본 실행은 태그 뒤에 `--stage main`으로 같은 명령을 돌리고, 사람 평가지는
  `python -X utf8 experiments/e5_human.py export --stage main --gen $G --model pythia-1.4b`로 만든다.

## D — E6 채점기 판정 (저장소 최상위에서)

E5 문장 991개(규칙 통과 P 후보 791, B1 80, H 40, B0 80)에 네 문항(a, b, c0, c1)을 묻는다. 판정기 두 개를 따로 돌린다.
두 모델 모두 판정기 검증 때 받아 둔 것이라 새로 내려받을 것은 없다. 문장마다 짧은 답 하나라 판정기당 수십 분 걸린다.

```bash
git pull
python -X utf8 experiments/e6_scorer.py judge --judge microsoft/phi-4
python -X utf8 experiments/e6_scorer.py judge --judge Qwen/Qwen2.5-14B-Instruct
```

- 출력: `results/e6/scorer/judge_phi-4-4bit/`, `results/e6/scorer/judge_qwen2.5-14b-instruct-4bit/` (`answers.csv`, `calls.jsonl`, `config.json`).
  중간에 끊겨도 다시 실행하면 `calls.jsonl`에 있는 답은 다시 묻지 않는다.
- 두 폴더를 커밋해서 올린다. `dev`와 `confirm`은 원래 PC에서 돌린다(연구자 라벨을 쓴다).

## E — E6 생성 파일럿: v2 vs v3 (저장소 최상위에서)

새 파일럿 10쌍 × 2형식 = 20칸을 두 방식으로 생성하고, phi-4로 보조 판정을 한다. 생성기는 E5와 같은 OLMo-2 32B(NF4)다.

```bash
git pull
python -X utf8 experiments/e6_generate.py --split pilot --method v2 --model allenai/OLMo-2-0325-32B-Instruct --load-4bit
python -X utf8 experiments/e6_generate.py --split pilot --method v3 --model allenai/OLMo-2-0325-32B-Instruct --load-4bit
python -X utf8 experiments/e6_pilot.py judge
```

- 출력: `results/e6/pilot/v2/olmo-2-0325-32b-instruct-4bit/`, `results/e6/pilot/v3/olmo-2-0325-32b-instruct-4bit/`,
  `results/e6/pilot/judge_phi-4-4bit/`. 끊겨도 다시 실행하면 끝난 시도는 다시 부르지 않는다.
- 세 폴더를 커밋해서 올린다. **연구자는 후보 목록(candidates.csv, attempts.jsonl)과 판정 결과를 열지 않는다.** 평가지는 원래 PC에서
  `e6_pilot.py sheet`로 만든다.

### E-2 — 2회차 (2026-12-07)

1회차와 같은 명령에 `--round 2`를 붙인다. 출력 폴더 끝에 `-r2`가 붙고, 1회차 결과는 그대로 남는다.

```bash
git pull
python -X utf8 experiments/e6_generate.py --split pilot --method v2 --round 2 --model allenai/OLMo-2-0325-32B-Instruct --load-4bit
python -X utf8 experiments/e6_generate.py --split pilot --method v3 --round 2 --model allenai/OLMo-2-0325-32B-Instruct --load-4bit
python -X utf8 experiments/e6_pilot.py judge --round 2
```

세 폴더(`v2/...-4bit-r2`, `v3/...-4bit-r2`, `judge_phi-4-4bit-r2`)를 커밋해서 올린다. 연구자는 후보 목록과 판정 결과를 열지 않는다.

## F — E7 Δ_p 검증 (docs/E7_DESIGN.md 8.2, 한 번만)

E5 본 실행에서 연구자가 평가한 P 문장 268개에 Δ_p를 재고, 미리 정한 기준으로 통과 여부를 본다. 청자 모델(Pythia-1.4B-deduped)만
쓰므로 몇 분이면 끝난다. 식(`src/e7.py`)과 기준은 이 명령을 돌리기 전에 커밋되어 있다.

```bash
git pull
python -X utf8 -m pytest -q tests/test_e7.py
python -X utf8 experiments/e7_dp_check.py
```

- 출력: `results/e7/dp_check/` (`metrics.json`, `rows.csv`, `config.json`). 커밋해서 올린다.
- 한 번만 돌린다. 결과를 보고 식이나 기준을 바꿔 다시 재지 않는다(8.2).

## G — E7 파일럿 A: v4 vs v2 (docs/E7_DESIGN.md 9.1)

새 파일럿 20쌍 × 2형식. 단계마다 모델 하나만 올리도록 명령을 나눴다(생성기 = OLMo-2 32B NF4, 청자 = Pythia-1.4B).
각 명령은 끊겨도 다시 돌리면 끝난 호출을 기록에서 읽고 이어 간다. 순서대로 돌린다.

```bash
git pull
python -X utf8 -m pytest -q tests/test_e7.py
M="--model allenai/OLMo-2-0325-32B-Instruct --load-4bit"
python -X utf8 experiments/e7_generate.py frames     --split pilot $M
python -X utf8 experiments/e7_generate.py frame_gate --split pilot
python -X utf8 experiments/e7_generate.py scenes     --split pilot $M
python -X utf8 experiments/e7_generate.py scene_dp   --split pilot
python -X utf8 experiments/e7_generate.py write      --split pilot $M
python -X utf8 experiments/e7_generate.py v2         --split pilot $M
python -X utf8 experiments/e7_generate.py score      --split pilot
python -X utf8 experiments/e7_generate.py report     --split pilot
python -X utf8 experiments/e7_pilot.py judge
```

- 출력: `results/e7/pilot/v4/olmo-2-0325-32b-instruct-4bit/`, `results/e7/pilot/v2/...`, `results/e7/pilot/scores/...`,
  `results/e7/pilot/judge_phi-4-4bit/`. 모두 커밋해서 올린다.
- **연구자는 후보 목록(candidates.csv, attempts.jsonl, scenes.jsonl)과 판정 결과를 열지 않는다.** `report`가 화면에 내는 것은
  파일럿 A 기준(가능 쌍 수, 채운 칸 비율, F5 통과율)뿐이다. A/B 평가지는 원래 PC에서 `e7_pilot.py sheet`로 만든다.

### G-2 — 파일럿 쌍 늘리기 (E7_DESIGN 9.3b)

새 쌍 24개(pilot_extra)에 F1~F3를 돌리고, 말장난 가능 쌍을 골라 파일럿 B를 20쌍으로 채운다. pilot의 1회차 결과는 그대로 쓴다.

```bash
git pull
python -X utf8 -m pytest -q tests/test_e7.py
M="--model allenai/OLMo-2-0325-32B-Instruct --load-4bit"
python -X utf8 experiments/e7_generate.py frames     --split pilot_extra $M
python -X utf8 experiments/e7_generate.py frame_gate --split pilot_extra
python -X utf8 experiments/e7_generate.py scenes     --split pilot_extra $M
python -X utf8 experiments/e7_generate.py scene_dp   --split pilot_extra
python -X utf8 experiments/e7_generate.py select     --split pilot_extra
python -X utf8 experiments/e7_generate.py write      --split pilot_extra --only-selected $M
python -X utf8 experiments/e7_generate.py v2         --split pilot_extra --only-selected $M
python -X utf8 experiments/e7_generate.py score      --split pilot_extra
python -X utf8 experiments/e7_generate.py report     --split pilot_extra
python -X utf8 experiments/e7_pilot.py judge
```

- `select`는 "pilot 가능 11쌍, 더 필요 9쌍, pilot_extra 가능 N/24쌍 → 고름 9쌍"처럼 한 줄을 낸다. 모자라면 그 수도 낸다.
- `results/e7/pilot_extra/`와 `results/e7/pilot/judge_phi-4-4bit/`를 커밋해서 올린다. 후보 목록과 판정 결과는 열지 않는다.

## H — E8 파일럿: 생성기 비교 (docs/E8_DESIGN.md)

새 파일럿 20쌍 × 2형식을 v2로, 생성기만 바꿔 두 번 만든다. Qwen2.5-32B-Instruct는 처음 실행할 때 Hugging Face에서 받는다
(원본 가중치 약 65GB, 4비트로 올림). 받기 전에 디스크 여유를 확인한다: `df -h ~/.cache/huggingface`

```bash
git pull
python -X utf8 experiments/e8_generate.py --split pilot --model allenai/OLMo-2-0325-32B-Instruct --load-4bit
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -X utf8 experiments/e8_generate.py --split pilot --model Qwen/Qwen2.5-32B-Instruct --load-4bit --double-quant
python -X utf8 experiments/e8_pilot.py judge
```

- 출력: `results/e8/pilot/olmo-2-0325-32b-instruct-4bit/`, `results/e8/pilot/qwen2.5-32b-instruct-4bit-dq/`, `results/e8/pilot/judge_phi-4-4bit/`.
  Qwen은 어휘가 커서 NF4만으로는 20GB GPU에 다 올라가지 않는다. 그래서 `--double-quant`를 붙인다(E8_DESIGN 8절).
  커밋해서 올린다. 끊겨도 다시 돌리면 끝난 시도는 기록에서 읽는다.
- 연구자는 후보 목록과 판정 결과를 열지 않는다. A/B 평가지는 원래 PC에서 `e8_pilot.py sheet`로 만든다.

## I — E9 판정기 검증 (docs/E9_DESIGN.md)

연구자의 기존 평가 문장 944개에 판정기마다 P(yes)를 매긴다. GPU PC 메모리(GPU 19.5GB, CPU 14GB)로는 70B를 못 올린다.
그래서 GPU에 들어가는 Gemma-3-27B와 Qwen3-32B를 Ollama로 돌린다(E9_DESIGN 9절).

**1. 모델을 받는다** (gemma3:27b 약 17GB, qwen3:32b 약 20GB).

```bash
ollama pull gemma3:27b
ollama pull qwen3:32b
```

**2. phi-4 기준선을 먼저 돌린다** (HF NF4). Ollama 모델이 GPU에 올라가 있지 않을 때 돌린다.

```bash
git pull
python -X utf8 experiments/e9_judge.py judge --backend hf --judge microsoft/phi-4 --q c0
```

**3. Ollama 판정이 되는지 짧게 확인한다.** 끝 줄에 `P(yes) 없음 0`이 나오면 된다. 이 시험 폴더(`-limit2`)는 커밋되지 않는다.

```bash
python -X utf8 experiments/e9_judge.py judge --backend ollama --judge gemma3:27b --q c0 --limit 2
```

**4. 판정한다.** 끊겨도 다시 돌리면 끝난 문장은 기록에서 읽는다. Qwen3에는 `--think false`를 붙이고, Gemma에는 붙이지 않는다.

```bash
python -X utf8 experiments/e9_judge.py judge --backend ollama --judge gemma3:27b --q c0
python -X utf8 experiments/e9_judge.py judge --backend ollama --judge gemma3:27b --q c1
python -X utf8 experiments/e9_judge.py judge --backend ollama --judge qwen3:32b --think false --q c0
python -X utf8 experiments/e9_judge.py judge --backend ollama --judge qwen3:32b --think false --q c1
```

- 출력: `results/e9/judge_phi-4-4bit_c0/`, `judge_gemma3-27b_c0/`, `judge_gemma3-27b_c1/`, `judge_qwen3-32b_c0/`, `judge_qwen3-32b_c1/`
  (각각 `scores.csv`, `calls.jsonl`, `config.json`). 다 돌면 `results/e9/`를 커밋해서 올린다. dev와 confirm은 원래 PC에서 돌린다.
- 연구자가 새로 평가할 것은 없다.

## J — E10 짝 비교 판정기 재검증 (docs/E10_DESIGN.md)

연구자의 기존 라벨 348비교(A/B 238 + E5 칸 안 110)에 짝 비교 판정을 매긴다. 모델은 E9에서 받은 gemma3:27b와 qwen3:32b를 그대로 쓴다.
비교마다 두 순서로 물으므로 조합 하나가 696회 호출이다. 끊겨도 다시 돌리면 끝난 호출은 기록에서 읽는다.

**1. 받는다.**

```bash
git pull
```

**2. 생각 모드 조합의 속도를 먼저 잰다.** 10회를 돌리고 끝 줄에 평균 초와 "전체 실행" 또는 "후보에서 뺀다"가 나온다.

```bash
python -X utf8 experiments/e10_judge.py judge --judge qwen3:32b --think true --method p2 --speed-check
```

**3. 생각 끈 6조합을 돌린다.** 끝 줄의 `A·B 확률 합 중앙값`이 0.9 안팎이면 정상이다.

```bash
python -X utf8 experiments/e10_judge.py judge --judge qwen3:32b --think false --method p1
python -X utf8 experiments/e10_judge.py judge --judge qwen3:32b --think false --method p2
python -X utf8 experiments/e10_judge.py judge --judge qwen3:32b --think false --method p3
python -X utf8 experiments/e10_judge.py judge --judge gemma3:27b --method p1
python -X utf8 experiments/e10_judge.py judge --judge gemma3:27b --method p2
python -X utf8 experiments/e10_judge.py judge --judge gemma3:27b --method p3
```

**4. 2에서 "전체 실행"이 나왔으면** 생각 모드 조합도 돌린다. "후보에서 뺀다"가 나왔으면 건너뛴다.

```bash
python -X utf8 experiments/e10_judge.py judge --judge qwen3:32b --think true --method p2
```

- 출력: `results/e10/dev/judge_<판정기>_<방식>/` (`scores.csv`, `calls.jsonl`, `config.json`), 속도 시험 `results/e10/dev/speed_qwen3-32b-think_p2.json`.
- 다 돌면 `results/e10/`를 커밋해서 올린다. dev는 원래 PC에서 돌린다.
- 연구자가 새로 평가할 것은 아직 없다. 관문을 넘으면 확인용 생성과 평가지 순서를 이 절에 더한다.

## K — E12 사람 말장난 학습 (docs/E12_DESIGN.md)

v2와 같은 OLMo-2 32B에 LoRA를 학습시킨다. 모델은 이미 받아 둔 것을 쓴다. 모든 명령은 끊겨도 같은 명령으로 이어 한다.
다른 프로그램이 GPU 메모리를 쓰지 않게 하고 시작한다. Ollama가 모델을 올려 두었으면 먼저 내린다.

**1. 받고 준비한다.** 새 패키지는 `peft` 하나다.

```bash
git pull
pip install peft
python -X utf8 -m pytest -q tests/test_e12.py
export PYTORCH_ALLOC_CONF=expandable_segments:True
```

**2. 메모리와 시간을 잰다.** 끝 줄에 "이 모델로 학습한다" 또는 "메모리가 모자라다"가 나오고, `hours_estimate`에 단계별 예상 시간이 나온다.

```bash
python -X utf8 experiments/e12_train.py fit
```

- `val_nll_text`와 `val_nll_eos`는 학습 전 토큰당 손실이다. 10을 넘거나 대화 서식이 맞지 않으면 "학습 전 값이 이상하다"를 내고 스스로 멈춘다. 이때도 알려 준다.
- "메모리가 모자라다"가 나오면 여기서 멈추고 알려 준다. 13B로 바꾸려면 약 27GB를 새로 받아야 한다.

**3. 학습한다.** 차례대로 돌린다.

```bash
python -X utf8 experiments/e12_train.py sft
python -X utf8 experiments/e12_train.py sample
python -X utf8 experiments/e12_train.py dpo
python -X utf8 experiments/e12_train.py check
```

- `sft`는 검증 NLL이 학습 전보다 내려가야 정상이다.
- `check` 끝 줄에 "점검 통과" 또는 "점검 실패"가 나온다.

**4. `results/e12/train/`을 커밋해서 올린다.** 점검 문장(`check_samples.csv`)은 열지 않는다.

```bash
git add results/e12/train
git commit -m "E12 training"
git push
```

**5. 점검을 통과했으면** 시험 문장을 만든다. 통과하지 못했으면 멈추고 알려 준다.

```bash
python -X utf8 experiments/e12_generate.py --method v2
python -X utf8 experiments/e12_generate.py --method v5
git add results/e12/ab
git commit -m "E12 test sentences"
git push
```

- 화면에는 개수만 나온다. `results/e12/ab/`의 파일은 평가가 끝나기 전에 열지 않는다.
- LoRA 가중치는 GPU PC의 `cache/e12/`에만 있다. 지우지 않는다.

## L — E13 생성 모델 선택 확인 (docs/E13_DESIGN.md)

새 120쌍(240칸)에서 본 실행과 같은 방법으로 후보를 만들고 phi-4로 판정한다. 새로 설치하거나 내려받을 것은 없다.
모든 명령은 끊겨도 같은 명령으로 이어 한다. 다른 프로그램이 GPU 메모리를 쓰지 않게 하고 시작한다.

**1. 받고 확인한다.**

```bash
git pull
python -X utf8 -m pytest -q tests/test_e13.py
```

**2. 생성과 선택.** 칸당 약 70초, 모두 약 5시간이다.

```bash
python -X utf8 experiments/e5v2_generate.py --stage e13 --model allenai/OLMo-2-0325-32B-Instruct --load-4bit
```

**3. 청자 점수와 판정.** 2번이 다 끝난 뒤에 돌린다. 판정은 100문장마다 걸린 시간이 나온다.

```bash
G=olmo-2-0325-32b-instruct-4bit
python -X utf8 experiments/e5v2_score.py  --stage e13 --gen $G --model pythia-1.4b --device cuda
python -X utf8 experiments/e5v2_select.py --stage e13 --gen $G --model pythia-1.4b
python -X utf8 experiments/e5v2_judge2.py --stage e13 --gen $G
```

**4. 결과를 올린다.**

```bash
git add results/e5/e13
git commit -m "E13 results"
git push
```

- 화면에는 진행 상황과 관문 통과율만 나온다. 성공률은 원래 PC에서 `experiments/e13_report.py`로 한 번 계산한다.
- `results/e5/e13/`의 파일은 분석이 끝나기 전에 열지 않는다. 중간에 성공률을 계산하지 않는다.
- 끝줄에 `판정 끝: …문장`이 나오면 완료다.
