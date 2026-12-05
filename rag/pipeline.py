"""RAG 진입점: 질문 → 검색 (상위 3개) → 문맥 → Claude 답변 → 검증·위험 안내.

사용 (저장소 루트에서, .venv 파이썬):
  python rag/pipeline.py "30대 직장인인데 세액공제 되는 연금 펀드 중 위험이 낮은 걸 추천해줘"
  python rag/pipeline.py --ids VA-06300 VA-06301        # 데이터셋 질문 ID (평가 질문 / 학습 질문)
  python rag/pipeline.py --file questions.txt           # 한 줄에 질문 하나
  python rag/pipeline.py --interactive                  # 한 번 켜 두고 질문을 계속 입력 (빈 줄이나 q 로 끝)
  옵션:
    --estimate      검색·문맥까지만 하고 Claude 호출 예상 비용만 계산 (입력 토큰은 count_tokens, 과금 없음)
    --no-generate   검색·문맥까지만 (API 를 부르지 않음)
    -k 3            문맥에 넣을 상품 수
결과: rag/outputs/run_<시각>.jsonl (질문마다 검색 결과, 문맥, 원본 답변, 검증 보고, 사용 토큰과 비용, 단계별 시간)
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
# numpy 2 + macOS Accelerate 의 행렬곱이 결과와 상관없이 내는 가짜 경고 (divide by zero / overflow in matmul) 를 숨긴다
warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*encountered in matmul")
warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn")

import context as ctx  # noqa: E402
import generate as gen  # noqa: E402
import verify as ver  # noqa: E402
from retrieve import Retriever  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "outputs"
EST_OUTPUT_TOKENS = (1500, 4000)            # thinking + JSON 답 추정 범위 (실측 전)


class Pipeline:
    def __init__(self, k=3, model=gen.MODEL, verbose=True):
        self.k, self.model = k, model
        self.retriever = Retriever(verbose=verbose)
        self._client = None

    def client(self):
        if self._client is None:
            self._client = gen.client()
        return self._client

    def retrieve(self, items):
        t0 = time.time()
        res = self.retriever.search(items, k=self.k)
        t1 = time.time()
        for r in res:
            r["context"] = ctx.build_context(r["top"])
            r["timing"] = dict(retrieve_s=round((t1 - t0) / len(res), 2))     # 여러 질문을 한 번에 넣으면 평균
        return res

    def estimate(self, res):
        cl = self.client()
        n_in = [gen.count_input_tokens(cl, r["question"], r["context"], self.model) for r in res]
        pin, pout = gen.PRICES[self.model]
        lo = sum(n_in) / 1e6 * pin + len(res) * EST_OUTPUT_TOKENS[0] / 1e6 * pout
        hi = sum(n_in) / 1e6 * pin + len(res) * EST_OUTPUT_TOKENS[1] / 1e6 * pout
        return dict(n=len(res), input_tokens=n_in, model=self.model, usd_low=round(lo, 4), usd_high=round(hi, 4))

    def warm_up(self):
        """새 질문 임베딩 모델을 미리 올린다 (첫 질문이 느려지지 않게)."""
        self.retriever.encoder().encode(["준비"], show_progress_bar=False)

    def answer(self, r):
        t0 = time.time()
        g = gen.generate(self.client(), r["question"], r["context"], self.model)
        t1 = time.time()
        a, rep = ver.verify(g["answer"], r["top"])
        t2 = time.time()
        timing = dict(r.get("timing", {}), generate_s=round(t1 - t0, 2), verify_s=round(t2 - t1, 3))
        return dict(generation=g, answer=a, verification=rep, text=ver.render(a), check=ver.render_check(a, rep, r["top"]),
                    cost_usd=round(gen.cost(g["usage"], self.model), 5), timing=timing)

    def run(self, items, generate=True):
        res = self.retrieve(items)
        if generate:
            for r in res:
                r.update(self.answer(r))
        return res


def slim(r):
    """저장용: 상품 전체 레코드 대신 ID·이름·점수만."""
    r = dict(r)
    r["top"] = [dict(rank=t["rank"], unit_id=t["unit_id"], members=t["members"], fund_name=t["product"]["fund_name"],
                     ltr_score=t["ltr_score"], stage1_rank=t["stage1_rank"]) for t in r["top"]]
    r["candidates"] = r["candidates"][:20]
    return r


def show(P, r, generate):
    """질문 하나: (필요하면 답변을 만들고) 출력한다. 반환: 이 질문의 API 비용."""
    print("\n" + "=" * 80)
    print(f"[{r['kind']}] {r['question']}")
    if not generate:
        print(ver.render_check(None, dict(unknown_ids=[], excerpt_found=0, excerpt_total=0, ids_in_text=[], excerpt_missing=[]), r["top"]))
        print(f"  시간: 검색 {r['timing']['retrieve_s']:.2f}초")
        return 0.0
    r.update(P.answer(r))
    print("-- 고객에게 보여줄 답변 --")
    print(r["text"])
    print("-- 확인용 (고객 화면에는 나오지 않음) --")
    print(r["check"])
    if r["generation"]["error"]:
        print(f"  오류: {r['generation']['error']}")
    t = r["timing"]
    print(f"  시간: 검색 {t['retrieve_s']:.2f}초, Claude 답변 {t['generate_s']:.1f}초, 검증 {t['verify_s']:.3f}초")
    print(f"  사용 토큰 {r['generation']['usage']}, ${r['cost_usd']:.4f}")
    return r["cost_usd"]


def save(path, r):
    path.parent.mkdir(exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(slim(r), ensure_ascii=False) + "\n")


def interactive(P, generate):
    t = time.time()
    P.warm_up()
    print(f"[준비] 임베딩 모델 불러옴 ({time.time() - t:.1f}초). 질문을 입력하세요. 빈 줄이나 q 를 입력하면 끝납니다.")
    path = OUT_DIR / f"run_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
    total, n = 0.0, 0
    while True:
        try:
            q = input("\n질문> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q or q.lower() in ("q", "quit", "exit"):
            break
        r = P.retrieve([q])[0]
        total += show(P, r, generate)
        save(path, r)
        n += 1
    if n:
        print(f"\n질문 {n}개, 저장: {path}" + (f"  (API 비용 합계 ${total:.4f})" if generate else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("questions", nargs="*")
    ap.add_argument("--ids", nargs="*", default=[])
    ap.add_argument("--file")
    ap.add_argument("-k", type=int, default=3)
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--no-generate", action="store_true")
    ap.add_argument("--interactive", action="store_true")
    a = ap.parse_args()
    items = list(a.questions) + list(a.ids)
    if a.file:
        items += [l.strip() for l in Path(a.file).read_text(encoding="utf-8").splitlines() if l.strip()]
    if not items and not a.interactive:
        ap.error("질문이나 --ids 를 주세요 (또는 --interactive)")
    t = time.time()
    P = Pipeline(k=a.k)
    print(f"[준비] {time.time() - t:.1f}초")
    if a.interactive:
        interactive(P, not a.no_generate)
        return
    if a.estimate:
        res = P.retrieve(items)
        e = P.estimate(res)
        print(f"\n질문 {e['n']}개, 모델 {e['model']}: 입력 토큰 {sum(e['input_tokens']):,} (질문당 {e['input_tokens']})")
        print(f"예상 비용 ${e['usd_low']:.3f} ~ ${e['usd_high']:.3f} (출력은 질문당 {EST_OUTPUT_TOKENS[0]:,}~{EST_OUTPUT_TOKENS[1]:,} 토큰으로 가정)")
        return
    path = OUT_DIR / f"run_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
    total = 0.0
    for it in items:                                  # 질문마다 따로 검색해서 질문별 시간을 잰다
        r = P.retrieve([it])[0]
        total += show(P, r, not a.no_generate)
        save(path, r)
    print(f"\n저장: {path}" + (f"  (API 비용 합계 ${total:.4f})" if not a.no_generate else ""))


if __name__ == "__main__":
    main()
