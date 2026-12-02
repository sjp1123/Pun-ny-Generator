# E6 채점기 개발 절반 (173 P·B1 문장)

기준선 phi-4 works_pair: 균형 정확도 0.630, (a) 아니오에 yes 0.62

## 문항별 (연구자 (a)·(b)·(c)와의 균형 정확도)

| 문항 | yes | vs (a) | vs (b) | vs (c) |
|---|---|---|---|---|
| phi-4-4bit:a | 0.17 | 0.552 | 0.412 | 0.444 |
| phi-4-4bit:a2 | 0.97 | 0.532 | 0.483 | 0.503 |
| phi-4-4bit:a3 | 0.17 | 0.576 | 0.326 | 0.419 |
| phi-4-4bit:b | 0.97 | 0.483 | 0.525 | 0.516 |
| phi-4-4bit:c0 | 0.68 | 0.530 | 0.669 | 0.630 |
| phi-4-4bit:c1 | 0.75 | 0.501 | 0.714 | 0.650 |
| qwen2.5-14b-instruct-4bit:a | 0.06 | 0.509 | 0.492 | 0.494 |
| qwen2.5-14b-instruct-4bit:a2 | 0.46 | 0.672 | 0.392 | 0.503 |
| qwen2.5-14b-instruct-4bit:a3 | 0.24 | 0.613 | 0.322 | 0.417 |
| qwen2.5-14b-instruct-4bit:b | 0.61 | 0.441 | 0.819 | 0.665 |
| qwen2.5-14b-instruct-4bit:c0 | 0.57 | 0.466 | 0.689 | 0.621 |
| qwen2.5-14b-instruct-4bit:c1 | 0.36 | 0.587 | 0.650 | 0.663 |

## 합성 상위 15개 (전체 84개는 metrics.json)

| 합성 | 균형 정확도 | κ | yes | (a) 아니오에 yes | 밋밋함에 yes |
|---|---|---|---|---|---|
| phi-4-4bit:c1 & qwen2.5-14b-instruct-4bit:b & phi-4-4bit:a2 | 0.696 | 0.369 | 0.55 | 0.54 | 0.36 |
| phi-4-4bit:c0 & qwen2.5-14b-instruct-4bit:b & phi-4-4bit:a2 | 0.695 | 0.359 | 0.51 | 0.46 | 0.36 |
| phi-4-4bit:c0 & qwen2.5-14b-instruct-4bit:b | 0.687 | 0.345 | 0.52 | 0.50 | 0.36 |
| phi-4-4bit:c1 & qwen2.5-14b-instruct-4bit:b | 0.684 | 0.350 | 0.57 | 0.62 | 0.36 |
| qwen2.5-14b-instruct-4bit:c1 & qwen2.5-14b-instruct-4bit:b | 0.678 | 0.296 | 0.33 | 0.21 | 0.00 |
| qwen2.5-14b-instruct-4bit:c1 & qwen2.5-14b-instruct-4bit:b & phi-4-4bit:a2 | 0.678 | 0.296 | 0.33 | 0.21 | 0.00 |
| qwen2.5-14b-instruct-4bit:c0 & qwen2.5-14b-instruct-4bit:b & phi-4-4bit:a2 | 0.672 | 0.308 | 0.47 | 0.46 | 0.18 |
| qwen2.5-14b-instruct-4bit:c1 | 0.663 | 0.274 | 0.36 | 0.21 | 0.09 |
| qwen2.5-14b-instruct-4bit:c1 & phi-4-4bit:a2 | 0.663 | 0.274 | 0.36 | 0.21 | 0.09 |
| qwen2.5-14b-instruct-4bit:c1 & phi-4-4bit:b | 0.663 | 0.274 | 0.36 | 0.21 | 0.09 |
| qwen2.5-14b-instruct-4bit:c1 & phi-4-4bit:b & phi-4-4bit:a2 | 0.663 | 0.274 | 0.36 | 0.21 | 0.09 |
| phi-4-4bit:c1 & phi-4-4bit:a2 | 0.662 | 0.343 | 0.73 | 0.67 | 0.55 |
| phi-4-4bit:c1 & phi-4-4bit:b & phi-4-4bit:a2 | 0.662 | 0.343 | 0.73 | 0.67 | 0.55 |
| qwen2.5-14b-instruct-4bit:c0 & qwen2.5-14b-instruct-4bit:b | 0.660 | 0.289 | 0.49 | 0.54 | 0.18 |
| phi-4-4bit:c1 | 0.650 | 0.321 | 0.75 | 0.75 | 0.55 |

| 청자 | AUC (c) | AUC (a) | AUC (b) | 판정+점수 고르기 | 점수만 고르기 |
|---|---|---|---|---|---|
| L0 | 0.536 | 0.365 | 0.857 | 0.775 | 0.700 |
| L1 | 0.640 | 0.523 | 0.953 | 0.775 | 0.675 |
| L2 | 0.660 | 0.695 | 0.654 | 0.875 | 0.775 |
| L3 | 0.604 | 0.618 | 0.731 | 0.850 | 0.750 |

평가한 P 문장 안 고르기: 무작위 0.740, 최선 1.000, 판정만 0.800 (40칸)

고름: {'rule': 'qwen2.5-14b-instruct-4bit:c1 & qwen2.5-14b-instruct-4bit:b', 'terms': ['qwen2.5-14b-instruct-4bit:c1', 'qwen2.5-14b-instruct-4bit:b'], 'listener': 'L2', 'met_a_no_cap': True}
