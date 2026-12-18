"""10단계: bi-encoder 파인튜닝 강화 변형을 차례로 돌린다 (GPU 서버). 실제 학습은 step8_finetune.py 가 한다.

변형 (모두 dev 1,000개로만 비교, test 는 쓰지 않는다)
  A  bge-m3, 어려운 부정 예시 2개 (1차 파인튜닝 모델 bge-m3-ft 의 상위 후보와 TF-IDF 후보를 번갈아), 3 에폭
  B  A + 코퍼스 자기지도 쌍 (상품명→글, 속성 나열→글) 추가: 처음 보는 상품 대비
  C  A 와 같은 방식으로 KURE-v1 에서 시작 (기반 모델 비교)
최종 (--final-auto): 위 변형 중 dev 임베딩 단독 NDCG@3 가 가장 높은 것의 방식·에폭으로,
  validation 6,400개 전부로 다시 학습한다 (이름 ft-final-<변형>). test 는 쓰지 않는다.

실행:
    python -u experiments/step10_variants.py --variants A,B,C
    python -u experiments/step10_variants.py --final-auto
CPU 시험:  python experiments/step10_variants.py --variants A,B --smoke --base /tmp/tiny
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "out"
STEP8 = str(Path(__file__).resolve().parent / "step8_finetune.py")

VARIANTS = {
    "A": dict(base="BAAI/bge-m3", negatives=2, mine="bge-m3-ft", epochs=3, corpus_pairs="none"),
    "B": dict(base="BAAI/bge-m3", negatives=2, mine="bge-m3-ft", epochs=3, corpus_pairs="both"),
    "C": dict(base="nlpai-lab/KURE-v1", negatives=2, mine="bge-m3-ft", epochs=3, corpus_pairs="none"),
    # 오답 정제 (21단계): C 와 같은 설정에서 어려운 부정 예시만 정제. 모델·규칙 기반이며 사람의 독립 판정이 아님
    "D1": dict(base="nlpai-lab/KURE-v1", negatives=2, mine="bge-m3-ft", epochs=3, corpus_pairs="none", denoise="rule"),
    "D2": dict(base="nlpai-lab/KURE-v1", negatives=2, mine="bge-m3-ft", epochs=3, corpus_pairs="none", denoise="ce"),
    "D3": dict(base="nlpai-lab/KURE-v1", negatives=2, mine="bge-m3-ft", epochs=3, corpus_pairs="none", denoise="both"),
    # 29단계 파일럿: train 500문항 상위 후보 5개를 Claude (Sonnet, 프롬프트 v2) 로 판정해 '적합' 을 부정 예시에서 뺀다
    "D4": dict(base="nlpai-lab/KURE-v1", negatives=2, mine="bge-m3-ft", epochs=3, corpus_pairs="none", denoise="llm"),
}


def run(name, v, extra):
    cmd = [sys.executable, "-u", STEP8, "--name", name, "--base", v["base"], "--negatives", str(v["negatives"]),
           "--epochs", str(v["epochs"]), "--corpus-pairs", v["corpus_pairs"]]
    if v.get("mine"):
        cmd += ["--mine", v["mine"]]
    if v.get("denoise"):
        cmd += ["--denoise", v["denoise"]]
    cmd += extra
    print("\n$ " + " ".join(cmd), flush=True)
    r = subprocess.run(cmd)
    if r.returncode != 0:
        print(f"[실패] {name} (코드 {r.returncode}). 다음으로 넘어간다", flush=True)
    return r.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="")
    ap.add_argument("--final-auto", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--base", default=None, help="스모크용: 모든 변형의 기반 모델을 이것으로 바꾼다")
    ap.add_argument("--mine-from", default=None, help="스모크용: 부정 예시를 뽑을 임베딩 이름")
    ap.add_argument("--mini-batch", type=int, default=None, help="GPU 메모리 부족 시 줄인다 (기본 16)")
    a = ap.parse_args()
    extra = ["--smoke"] if a.smoke else []
    if a.mini_batch:
        extra += ["--mini-batch", str(a.mini_batch)]
    if a.variants:
        for k in a.variants.split(","):
            v = dict(VARIANTS[k])
            if a.base:
                v["base"] = a.base
            if a.mine_from:
                v["mine"] = a.mine_from
            run(f"ft-{k}", v, extra)
    if a.final_auto:
        best = None
        for k, v in VARIANTS.items():
            if k.startswith("D"):                         # 정제 변형은 train 5,400 전용 실험이라 최종 학습 후보가 아니다
                continue
            rp = OUT / f"finetune_ft-{k}_report.json"
            if rp.exists():
                rep = json.loads(rp.read_text(encoding="utf-8"))
                b = rep["best"]
                print(f"변형 {k}: dev 임베딩 단독 NDCG@3 {b['NDCG@3']:.4f} (에폭 {b['epoch']}) / 파인튜닝 전 {rep['zero_shot']['NDCG@3']:.4f}")
                if best is None or b["NDCG@3"] > best[1]:
                    best = (k, b["NDCG@3"], b["epoch"])
        if best is None:
            raise SystemExit("변형 결과 (finetune_ft-*_report.json) 가 없다")
        k, _, ep = best
        v = dict(VARIANTS[k], epochs=ep, mine=f"ft-{k}")
        if a.base:
            v["base"] = a.base
        print(f"최종 모델: 변형 {k} 방식, {ep} 에폭, validation 6,400개 전부로 학습 → ft-final-{k}")
        run(f"ft-final-{k}", v, extra + ["--final"])


if __name__ == "__main__":
    main()
