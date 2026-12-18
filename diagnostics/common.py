"""진단 스크립트 공용 부분: 데이터 읽기 + TF-IDF 전체 순위 계산 (캐시).

기존 코드를 그대로 가져다 쓴다.
  - retrieval/tfidf/tfidf.py   : 토큰화 · 벡터화기 설정 (results/tfidf/best_configs.json 의 설정)
  - evaluation/evaluation.py   : recall_at_k / ndcg_at_k
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]          # 저장소 루트
sys.path.insert(0, str(ROOT / "evaluation"))
sys.path.insert(0, str(ROOT / "retrieval" / "common"))
sys.path.insert(0, str(ROOT / "retrieval" / "tfidf"))
import evaluation as ev      # noqa: E402
import tfidf as tf           # noqa: E402  (retrieval/tfidf/tfidf.py)

DATA = ROOT / "data" / "processed" / "v3"
OUT = ROOT / "diagnostics" / "out"                  # 결과 파일은 여기에 쌓인다
CACHE = ROOT / "scratch" / "diag"                   # scratch/ 는 .gitignore 대상
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)

# ★ 바꿔 볼 곳: 진단할 모델 설정. best_configs.json 의 두 설정과 같다.
MODELS = {
    "tfidf":       dict(ngram=[1, 1], sublinear=False, max_df=0.5, min_df=2),
    "tfidf-ngram": dict(ngram=[1, 3], sublinear=True,  max_df=0.5, min_df=1),
}
MAX_RANK = 200   # 질문마다 상위 몇 개까지 순위를 저장할지


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load(split="validation"):
    corpus = read_jsonl(DATA / "corpus.jsonl")
    questions = read_jsonl(DATA / f"{split}.jsonl")
    return corpus, questions


def get_ranked(model, split="validation"):
    """{question_id: 상위 MAX_RANK 개 unit_id (1위부터)}. 처음엔 계산하고, 다음부터는 캐시를 읽는다."""
    path = CACHE / f"ranked_{model}_{split}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    corpus, questions = load(split)
    test = read_jsonl(DATA / "test.jsonl") if split != "test" else questions
    val = questions if split == "validation" else read_jsonl(DATA / "validation.jsonl")
    toks = tf.get_tokens(corpus, val, test)           # 공통 Kiwi 토큰화 (처음엔 몇 분 걸림, 이후 캐시)
    unit_ids = [d["unit_id"] for d in corpus]
    ranked = tf.rank_top_k(tf.make_vectorizer(MODELS[model]), toks["corpus"], toks[split],
                           unit_ids, k=MAX_RANK)
    res = {q["question_id"]: r for q, r in zip(questions, ranked)}
    path.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    return res


def refs(q):
    """정답 unit_id 집합. (validation.jsonl 에서는 이미 list 로 읽힌다. 문자열이면 literal_eval)"""
    r = q["reference_unit_ids"]
    if isinstance(r, str):
        import ast
        r = ast.literal_eval(r)
    return set(r)
