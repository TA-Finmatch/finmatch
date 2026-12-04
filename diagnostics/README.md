# 0단계 진단 (TF-IDF)

세 스크립트는 기존 코드를 그대로 씁니다: `retrieval/tfidf/tfidf.py`(토큰화·벡터화), `evaluation/evaluation.py`(Recall 계산).
저장소 **루트**에서 실행하세요. 처음 한 번은 Kiwi 토큰화 때문에 몇 분 걸리고, 순위는 `scratch/diag/`에 캐시됩니다.

```bash
pip install -r requirements.txt
python diagnostics/01_recall_at_k.py      # (1) Recall@3/10/50/100/200
python diagnostics/02_ceiling.py          # (2) 같은 search_text 그룹의 상한
python diagnostics/03_failures.py         # (3) 유형별 실패 분석 (인자: tfidf | tfidf-ngram)
```
결과 파일은 `diagnostics/out/`에 생깁니다. 바꿔 볼 값은 각 파일 위쪽의 `★` 주석에 모아 두었습니다.

## 읽는 법
1. **Recall@K**: R@100 은 높은데 R@3 이 낮으면 순위 문제(재순위화·하이브리드), R@100 도 낮으면 표현 문제(임베딩·질의 변환). `all@K` 는 정답을 전부 넣은 질문 비율.
2. **상한**: 쌍둥이 그룹 정답 비율과, 그 때문에 못 넘는 기대 Recall@3 상한. 상한이 현재 점수보다 한참 높으면 중복 그룹은 주된 원인이 아님.
3. **실패 분석**: 표(유형별 top3 전멸률, 정답 최고순위 중앙값, 유형 일치율)와 `out/failures_*.md`(질문·정답·top-3 나란히) 를 보고 원인을 직접 분류.
