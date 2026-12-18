# finmatch

투자자가 쓴 질문(한국어)을 보고, 펀드 상품 3,930개 중 알맞은 상품 3개를 찾아 주는 검색 과제입니다.
데이터는 AI Hub 데이터(질문·정답 상품 라벨, 원천 상품 8,000개)이고, 평가는 상위 3개 기준 Recall@3 · NDCG@3 · Precision@3 입니다.

- 질문: validation 6,400개 (설정 선택용, 그중 dev 1,000개를 따로 떼어 비교에 씀), test 801개 (최종 평가에 한 번만 사용)
- 검색 단위: 같은 펀드 · 같은 가입 구분 · 같은 문서 내용인 상품을 묶은 3,930개 (`data/processed/v3/corpus.jsonl`)
- 질문 유형 3가지: 고객특성 강조형, 투자성향 및 조건기반형, 상품 비교 추천형

## 결과 (test 801개)

| 시스템 | NDCG@3 | Recall@3 | Precision@3 |
|---|---|---|---|
| 제안서 기준선: TF-IDF 1-gram | 0.0948 | 0.0870 | 0.0849 |
| 실험 기준선: TF-IDF 1~3-gram | 0.1361 | 0.1255 | 0.1232 |
| 1단계 점수 결합 (문서 확장 + 유형 보너스 + 파인튜닝 bge-m3) | 0.2871 | 0.2628 | 0.2555 |
| 1단계 점수 결합 (문서 확장 + 유형 보너스 + 파인튜닝 KURE-v1) | 0.3075 | 0.2846 | 0.2763 |
| **최종: 위 후보 100개 + LambdaMART 재순위 (33개 특징)** | **0.3372** | **0.3077** | **0.2988** |

질문 유형별 최종 NDCG@3: 고객특성 강조형 0.420, 투자성향 및 조건기반형 0.413, 상품 비교 추천형 0.151.
모든 설정은 validation(dev)으로만 골랐고, test 는 설정을 고정한 뒤 한 번만 채점했습니다.

## 최종 파이프라인

```
질문
 └─ 1단계 후보 생성 (질문마다 점수를 합쳐 상위 100개)
     점수 = TF-IDF(Kiwi 형태소, 1~3-gram) + λ(=1) × 문서 확장 점수
          + δ(=4) × 파인튜닝 KURE-v1 임베딩 코사인 (질문별 min-max)
          + β(=1) × 질문에서 뽑은 상품유형과 맞으면 주는 보너스
 └─ 2단계 재순위: LightGBM LambdaMART
     특징 33개 = 성분 점수·순위·격차, 분류기의 상품유형/위험등급 확률, 상품 인기, 상품 속성, 상위 10개 안의 같은 펀드/유형 비율
 └─ 상위 3개
```

| 순서 | 파일 | 하는 일 |
|---|---|---|
| 1 | `experiments/step1_baseline.py` | TF-IDF 1~3-gram 기준선과 후보 파일 (`candidates_baseline_*`) |
| 2 | `experiments/step2_embeddings.py` | 문장 임베딩 계산·저장 (다른 단계가 쓰는 공용 함수 포함) |
| 3 | `experiments/step4_types.py`, `step4_type_map.json` | 질문 마지막 문장에서 상품유형 추출 규칙 |
| 4 | `experiments/step4_candidates.py` | 유형 보너스 (β) |
| 5 | `experiments/step5_expand.py` | 문서 확장 (상품마다 그 상품이 정답인 학습 질문 글을 붙여 따로 TF-IDF), train/dev 분할 |
| 6 | `experiments/step8_finetune.py`, `step10_variants.py` | 임베딩 파인튜닝 (KURE-v1, 어려운 부정 예시 2개, 3 에폭, GPU) |
| 7 | `experiments/step6_embed_combine.py` | 1단계 점수 결합 (δ, β 선택) |
| 8 | `experiments/step11_prior.py` | 질문 → 상품유형·위험등급 분류기 (LambdaMART 특징) |
| 9 | `experiments/step12_ltr.py` | LambdaMART 학습·dev 평가·test 채점 |
| 10 | `experiments/step35_ltr_save.py` | 최종 LambdaMART 모델 저장 (`results/experiments/models/`) |
| 보조 | `experiments/step7_aux_eval.py` | 상위 3개가 정답과 얼마나 비슷한지, 질문 조건을 지키는지 보는 보조 지표 |

GPU 학습(파인튜닝)은 RunPod 에서 했습니다. 방법은 `experiments/RUNPOD.md` 와 `experiments/run_final_model_runpod.sh` 에 있습니다.

## RAG 추천 답변과 데모 웹

검색 상위 3개 상품을 Claude 에 넘겨 근거가 있는 추천 답변을 만드는 코드는 `rag/` 에, 브라우저 데모는 `web/` 에 있습니다.

| 단계 | 파일 | 하는 일 |
|---|---|---|
| 0 | `rag/route.py` | 입력 분류 (Claude Haiku 5.5): 추천 요청 / 조건 부족 / 관계없는 말. 대화가 이어지면 검색용 질문 한 문장으로 다시 씀 |
| 1 | `rag/retrieve.py` | 위 최종 검색 파이프라인 (후보 100개 → LambdaMART) 으로 상위 3개 상품 |
| 2 | `rag/context.py` | 상품 정보를 프롬프트용 글로 정리 |
| 3 | `rag/generate.py` | Claude 로 추천 이유 · 근거 인용 · 유의점 답변 생성 (JSON) |
| 4 | `rag/verify.py` | 상품 ID · 인용 검증, 상품명 · 위험 안내 붙이기 |
| 진입점 | `rag/pipeline.py` | 위 단계를 차례로 실행 (`--interactive` 로 대화형) |
| 평가 | `rag/evaluate.py` | 검색 지표, 자동 점검, LLM 판정 |
| 데모 | `web/` | 데모 모드 (`/`) 와 챗봇 모드 (`/chat`). 실행 방법은 `web/README.md` |

RAG 와 데모를 돌리려면 파인튜닝 임베딩 모델 파일 (`experiments/out/`, 약 2.2GB, git 에 없음) 과 저장소 루트 `.env` 의 `ANTHROPIC_API_KEY` 가 필요합니다.

## 시도했지만 최종에 넣지 않은 것

NLP 방법을 넓게 비교했고, dev 에서 최종 파이프라인보다 나아지지 않은 시도는 아래와 같습니다.
대표 스크립트는 `experiments/archive/` 에, 결과 파일은 `results/` 에 있습니다. 표에 없는 세부 스크립트는 git 이력에 있습니다.

| 시도 | 파일 | 결과 | 결론 |
|---|---|---|---|
| 토픽 모델 (LSA, NMF, LDA) | `retrieval/topic/topic.py` | test NDCG@3: LSA 0.0983, NMF 0.0308, LDA 0.0111 (TF-IDF 1-gram 0.0945) | 기준선과 비슷하거나 낮음 |
| 문장 임베딩 단독 (ko-sroberta, bge-m3, KURE-v1) | `experiments/step2_embeddings.py` | validation NDCG@3 0.002 ~ 0.025 (TF-IDF 1~3-gram 0.144) | 단독으로는 약함 → 파인튜닝 후 점수 결합으로 사용 |
| TF-IDF 후보 + 임베딩 하이브리드 (선형, RRF) | `archive/step3_hybrid.py` | 최적 α=1.0 (= TF-IDF 그대로), RRF 는 하락 | 파인튜닝 전 임베딩으로는 효과 없음 |
| KURE-v2 (ColBERT, MaxSim) | `archive/step2b_kure_v2_colbert.py` | dev NDCG@3 0.017 | 채택 안 함 |
| BM25 (단독, 1단계, LambdaMART) | `archive/step23_bm25.py` | 단독 dev 0.145 (TF-IDF 0.137), LambdaMART 후 둘 다 0.352 | 최종 결과 차이 없음 |
| cross-encoder 재순위 (bge-reranker-v2-m3 파인튜닝) | `archive/step9_rerank.py` | `results/experiments/rerank_rr-v2m3_report.json` | 채택 안 함 |
| LambdaMART 특징 추가 (cross-encoder, BM25, LSA, 조건 일치) | `archive/step13_ltr_features.py` | test NDCG@3 0.3331 (최종 0.3372) | 채택 안 함 |
| 투자전략 일치 특징 | `archive/step17_strategy.py` | dev 개선 없음 | 채택 안 함 |
| 거짓 부정 예시 정제 (규칙, cross-encoder, LLM 판정) | `archive/step21_denoise.py` | `results/experiments/finetune_ft-D*_report.json` | 채택 안 함 |
| LLM 라벨 판정 (Claude) 과 사람 판정 일치도 | `archive/step28_llm_judge.py` | 사람과 Cohen's κ 0.50 (200쌍) | 라벨 보강은 참고용 |
| LLM 재순위 (상위 20개 → 3개) | `archive/step31_llm_rerank.py` | dev100 시험 | 채택 안 함 |
| 1단계 임베딩 교체 | `archive/step30_swap_embedding.py` | `results/experiments/step30_*_dev.json` | 채택 안 함 |
| LambdaMART 학습 목적·범위 변경 | `archive/step32_ltr_objective.py` | `results/experiments/step32_objective_dev.json` | 채택 안 함 |
| 이웃 질문 특징 | `archive/step33_neighbor_feats.py` | `results/experiments/step33_results.json` | 채택 안 함 |
| dev 오류 분석 | `archive/step16_analysis.py` | 실패 유형 분류 | 분석용 |

## 재현 방법

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

1. 데이터: AI Hub 원천 데이터를 받아 `preprocessing/` 로 `data/processed/v3/` 를 만듭니다 (`preprocessing/README.md`).
2. 저장소 루트에서 위 표 순서대로 실행합니다. 각 스크립트 맨 위 주석에 사용법이 있습니다. 중간 산출물(후보, 임베딩)은 `experiments/out/` 에 생기고 git 에는 올리지 않습니다.
3. 평가: `python evaluation/evaluation.py --questions data/processed/v3/test.jsonl --predictions <결과>.jsonl`

파인튜닝한 임베딩 모델 가중치(약 2.2GB)는 용량 때문에 저장소에 넣지 않았습니다. LambdaMART 모델(276KB)은 `results/experiments/models/` 에 있습니다.

## 폴더 구조

```
finmatch/
├─ data/processed/        전처리된 데이터 (v3 사용)
├─ preprocessing/         데이터 정리, 펀드 묶기, 라벨 매핑, 검토 기록 (review/)
├─ retrieval/
│  ├─ common/             팀 공통 Kiwi 토큰화
│  ├─ tfidf/              TF-IDF 기준선
│  └─ topic/              토픽 모델 (LSA, NMF, LDA)
├─ evaluation/            공통 평가 코드
├─ diagnostics/           0단계 진단 (Recall@K, 상한, 실패 분석)
├─ experiments/           최종 파이프라인 스크립트
│  ├─ archive/            최종에 넣지 않은 시도의 대표 스크립트
│  └─ splits/             train/dev 질문 분할 ID
├─ rag/                  RAG 추천 답변 (분류 → 검색 → 문맥 → 생성 → 검증)
├─ web/                  데모 웹 (FastAPI, 데모 모드 · 챗봇 모드)
├─ results/
│  ├─ tfidf/, topic/      방법별 결과
│  └─ experiments/        지표, 파인튜닝 리포트, dev 비교, 최종 LambdaMART 모델
├─ requirements.txt
└─ README.md
```
