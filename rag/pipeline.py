"""RAG 진입점: (새 질문이면) 입력 분류 → 검색 (상위 3개) → 문맥 → Claude 답변 → 검증·위험 안내.

새 질문은 먼저 Haiku 5.5 로 분류한다 (route.py). 추천 요청이 아니면 (조건 부족 / 관계없는 말)
검색과 답변 생성을 하지 않고 짧은 안내만 돌려준다. 데이터셋 질문 ID 와 --no-generate / --estimate 는 분류하지 않는다.
대화 이어 가기: handle(질문, history=[...]) 로 이전 대화를 넘기면, 분류 단계가 대화 전체를 검색용 질문 한 문장으로 다시 쓰고
그 문장으로 검색·답변한다. history 는 부르는 쪽 (웹, 대화형 모드) 이 들고 있고, history_turn(r) 로 이번 턴을 덧붙인다.

사용 (저장소 루트에서, .venv 파이썬):
  python rag/pipeline.py "30대 직장인인데 세액공제 되는 연금 펀드 중 위험이 낮은 걸 추천해줘"
  python rag/pipeline.py --ids VA-06300 VA-06301        # 데이터셋 질문 ID (평가 질문 / 학습 질문)
  python rag/pipeline.py --file questions.txt           # 한 줄에 질문 하나
  python rag/pipeline.py --interactive                  # 한 번 켜 두고 대화를 이어 감 (새 대화: r, 끝: 빈 줄이나 q)
  옵션:
    --estimate      검색·문맥까지만 하고 Claude 호출 예상 비용만 계산 (입력 토큰은 count_tokens, 과금 없음)
    --no-generate   검색·문맥까지만 (API 를 부르지 않음, 입력 분류도 하지 않음)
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
import route as rt  # noqa: E402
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

    def route(self, item, history=None):
        """새 질문 글만 분류한다. 데이터셋 질문 ID 는 None (분류하지 않음)."""
        if not isinstance(item, str) or item in self.retriever.test_pos or item in self.retriever.val_pos:
            return None
        t0 = time.time()
        d = rt.classify(self.client(), item, history=history)
        d["route_s"] = round(time.time() - t0, 2)
        return d

    def handle(self, item, generate=True, history=None):
        """질문 하나를 끝까지: 분류 → (추천 요청이면) 검색 → 답변. 추천 요청이 아니면 안내만 담은 결과.
        history: 이전 대화 [{"role": "user" | "assistant", "text": ...}] (오래된 것부터). 있으면 다시 쓴 한 문장으로 검색한다."""
        ro = self.route(item, history) if generate else None
        if ro and ro["category"] != "recommend":
            return dict(kind="새 질문", input=item, question=item, route=ro, routed=True, text=ro["reply"],
                        cost_usd=ro["cost_usd"], timing=dict(route_s=ro["route_s"]))
        query = ro["query"] if (ro and history and ro.get("query")) else item
        r = self.retrieve([query])[0]
        r["input"] = item                            # 고객이 실제로 입력한 말 (question 은 검색·답변에 쓴 문장)
        if ro:
            r["route"] = ro
            r["timing"] = dict(route_s=ro["route_s"], **r["timing"])
        if generate:
            r.update(self.answer(r))
            if ro:
                r["cost_usd"] = round(r["cost_usd"] + ro["cost_usd"], 6)
        return r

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
        return [self.handle(it, generate) for it in items]


def history_turn(r):
    """이번 턴을 history 에 덧붙일 두 줄로. 답변은 길어서 첫 문장과 추천 상품 이름만 남긴다."""
    user = dict(role="user", text=r.get("input", r["question"]))
    if r.get("routed"):
        return [user, dict(role="assistant", text=r["text"])]
    a = r.get("answer")
    if not a:
        return [user]
    names = [x["product_name"] for x in a.get("recommendations", [])]
    said = a.get("headline", "") + (f" (추천: {', '.join(names)})" if names else " (맞는 상품 없음)")
    return [user, dict(role="assistant", text=said.strip())]


def slim(r):
    """저장용: 상품 전체 레코드 대신 ID·이름·점수만."""
    r = dict(r)
    if "top" not in r:                               # 분류에서 멈춘 입력 (검색 안 함)
        return r
    r["top"] = [dict(rank=t["rank"], unit_id=t["unit_id"], members=t["members"], fund_name=t["product"]["fund_name"],
                     ltr_score=t["ltr_score"], stage1_rank=t["stage1_rank"]) for t in r["top"]]
    r["candidates"] = r["candidates"][:20]
    return r


ROUTE_LABEL = {"recommend": "추천 요청", "need_info": "조건 부족", "unrelated": "관계없는 말"}


def route_line(ro):
    s = f"  입력 분류: {ROUTE_LABEL.get(ro['category'], ro['category'])} ({ro['route_s']:.1f}초, ${ro['cost_usd']:.5f})"
    return s + (f"  오류: {ro['error']}" if ro.get("error") else "")


def show(r, generate):
    """P.handle 결과 하나를 출력한다. 반환: 이 질문의 API 비용."""
    print("\n" + "=" * 80)
    print(f"[{r['kind']}] {r.get('input', r['question'])}")
    if r.get("input") and r["input"] != r["question"]:
        print(f"  (대화를 합친 검색용 질문: {r['question']})")
    if r.get("routed"):
        print("-- 고객에게 보여줄 답변 --")
        print(r["text"])
        print("-- 확인용 (고객 화면에는 나오지 않음) --")
        print(route_line(r["route"]) + "  → 검색·답변 생략")
        return r["cost_usd"]
    if not generate:
        print(ver.render_check(None, dict(unknown_ids=[], excerpt_found=0, excerpt_total=0, ids_in_text=[], excerpt_missing=[]), r["top"]))
        print(f"  시간: 검색 {r['timing']['retrieve_s']:.2f}초")
        return 0.0
    print("-- 고객에게 보여줄 답변 --")
    print(r["text"])
    print("-- 확인용 (고객 화면에는 나오지 않음) --")
    print(r["check"])
    if r.get("route"):
        print(route_line(r["route"]))
    if r["generation"]["error"]:
        print(f"  오류: {r['generation']['error']}")
    t = r["timing"]
    pre = f"분류 {t['route_s']:.1f}초, " if "route_s" in t else ""
    print(f"  시간: {pre}검색 {t['retrieve_s']:.2f}초, Claude 답변 {t['generate_s']:.1f}초, 검증 {t['verify_s']:.3f}초")
    print(f"  사용 토큰 {r['generation']['usage']}, ${r['cost_usd']:.4f} (분류 포함)" if r.get("route") else
          f"  사용 토큰 {r['generation']['usage']}, ${r['cost_usd']:.4f}")
    return r["cost_usd"]


def save(path, r):
    path.parent.mkdir(exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(slim(r), ensure_ascii=False) + "\n")


def interactive(P, generate):
    t = time.time()
    P.warm_up()
    print(f"[준비] 임베딩 모델 불러옴 ({time.time() - t:.1f}초). 질문을 입력하세요. "
          "앞 대화를 기억합니다. r 을 입력하면 새 대화, 빈 줄이나 q 를 입력하면 끝납니다.")
    path = OUT_DIR / f"run_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
    total, n, history = 0.0, 0, []
    while True:
        try:
            q = input("\n질문> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q or q.lower() in ("q", "quit", "exit"):
            break
        if q.lower() in ("r", "reset"):
            history = []
            print("[새 대화] 앞 대화를 지웠어요.")
            continue
        r = P.handle(q, generate, history=history)
        total += show(r, generate)
        history = (history + history_turn(r))[-2 * rt.MAX_TURNS:]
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
        r = P.handle(it, not a.no_generate)
        total += show(r, not a.no_generate)
        save(path, r)
    print(f"\n저장: {path}" + (f"  (API 비용 합계 ${total:.4f})" if not a.no_generate else ""))


if __name__ == "__main__":
    main()
