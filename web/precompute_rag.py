"""예시 질문 (기본: 예시 1~4) 의 RAG 답변을 미리 만들어 rag_answers_cache.jsonl 에 덧붙인다.
키 없이 예시를 보여 주고 싶을 때 미리 만들어 두는 것이다. 서버는 키가 없을 때만 이 저장본을 쓰고,
키가 있으면 (가짜 Claude 포함) 예시 질문도 실시간으로 답한다 (2026-12-07).

서버와 같은 검색 (rag_bridge.search) 과 같은 열쇠 (rag_bridge.cache_key) 를 쓰므로, 여기서 만든 저장본을 서버가 바로 쓴다.
이미 같은 열쇠의 저장본이 있으면 건너뛴다 (돈이 들지 않음). 지시문 · 모델 · 검색 결과가 바뀌면 열쇠가 달라져 다시 만든다.
저장하는 것은 Claude 원답 (JSON) 이고, 검증 · 위험 안내는 서버가 꺼낼 때마다 새로 돌린다.
질문 · 답변 글은 화면에 찍지 않는다 (질문 ID · 상태 · 토큰 · 비용만).

사용 (저장소 루트에서, RAG 를 돌리는 파이썬으로):
  .venv/bin/python web/precompute_rag.py --dry-run          # API 를 부르지 않고, 무엇이 저장돼 있고 무엇을 만들지 보여 줌
  .venv/bin/python web/precompute_rag.py                    # 없는 것만 Claude 로 만든다 (ANTHROPIC_API_KEY 필요, 질문당 약 10초)
  .venv/bin/python web/precompute_rag.py --ids VA-06931     # 특정 test 질문만
저장 위치: web/rag_answers_cache.jsonl (git 에 올리지 않음). 환경변수 FINMATCH_RAG_CACHE 로 바꿀 수 있다.
FINMATCH_FAKE_CLAUDE=1 이면 가짜 Claude 로 만든다 (시험용. 시험이 임시 저장본을 채울 때만 쓴다).
"""
import argparse
import os
import sys
import time

import rag_bridge as rb


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ids", nargs="*", default=rb.EXAMPLE_IDS, help="test 질문 ID (기본: 예시 1~4)")
    ap.add_argument("--dry-run", action="store_true", help="API 를 부르지 않는다")
    a = ap.parse_args()

    if rb.fake_enabled() and not os.environ.get("FINMATCH_RAG_CACHE"):
        sys.exit("가짜 Claude (FINMATCH_FAKE_CLAUDE=1) 로는 진짜 저장본에 쓰지 않아요. FINMATCH_RAG_CACHE 로 임시 파일을 주세요.")
    if not a.dry_run and not rb.fake_enabled() and not rb.has_key():
        sys.exit("ANTHROPIC_API_KEY 가 없어요. 키를 넣고 다시 돌리거나, --dry-run 으로 확인만 하세요.")

    secs = rb.start(verbose=False)
    cache = rb.AnswerCache()
    print(f"[준비] {secs:.1f}초 · 저장본 {len(cache)}개 ({rb.CACHE_PATH.name}"
          + (f", 깨진 줄 {cache.bad_lines}개 건너뜀" if cache.bad_lines else "") + ")")
    print(f"모델 {rb.gen.MODEL} · 지시문 {rb.gen.PROMPT_VERSION} · effort {rb.gen.EFFORT} · 문맥 상품 {rb.K_ANSWER}개")

    todo, total = 0, 0.0
    for qid in a.ids:
        if rb.dataset_question(qid) is None:
            print(f"  {qid}: test 질문에 없는 ID 라 건너뜀")
            continue
        r = rb.search(qid)
        key = rb.cache_key(r["question"], r["context"])
        if cache.get(key) is not None:
            print(f"  {qid}: 저장본 있음 (열쇠 {key[:12]})")
            continue
        todo += 1
        if a.dry_run:
            print(f"  {qid}: 저장본 없음 → 만들 예정 (열쇠 {key[:12]}, 문맥 {len(r['context']):,}자)")
            continue
        t0 = time.time()
        g = rb.gen.generate(rb.State.P.client(), r["question"], r["context"], rb.gen.MODEL)
        cost = rb.gen.cost(g["usage"], rb.gen.MODEL)
        total += cost
        if g["answer"] is None:
            print(f"  {qid}: 실패 ({g['error']}) · {time.time() - t0:.1f}초 · ${cost:.4f} → 저장하지 않음")
            continue
        res = rb.answer_from_generation(r, g)
        cache.add(rb.cache_record(key, r, g))
        rep = res["verification"]
        print(f"  {qid}: 저장함 (열쇠 {key[:12]}) · 추천 {len(res['answer']['recommendations'])}개 · "
              f"발췌 확인 {rep['excerpt_found']}/{rep['excerpt_total']} · 없는 ID {len(rep['unknown_ids'])}개 · "
              f"토큰 {g['usage']} · {time.time() - t0:.1f}초 · ${cost:.4f}")
    if a.dry_run:
        print(f"\n[미리 보기] 새로 만들 것 {todo}개. API 는 부르지 않았어요.")
    else:
        print(f"\n새로 만든 것 {todo}개 시도 · 비용 합계 ${total:.4f} · 저장본 {len(cache)}개")


if __name__ == "__main__":
    main()
