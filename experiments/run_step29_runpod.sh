#!/usr/bin/env bash
# 29단계 RunPod 실행 (맥북에서 실행). 변형 D1 (규칙 정제) 과 D4 (LLM 판정 정제) 를 KURE-v1 로 학습한다.
#
# 사용 (저장소 루트에서, IP/PORT 는 RunPod Connect 화면의 "SSH over exposed TCP"):
#   bash experiments/run_step29_runpod.sh upload <IP> <PORT>   # 필요한 파일 17개 올리기 + 개수 확인
#   bash experiments/run_step29_runpod.sh start  <IP> <PORT>   # 의존성 설치 후 학습을 백그라운드로 시작 (약 70분)
#   bash experiments/run_step29_runpod.sh status <IP> <PORT>   # 로그 끝부분과 '정제:' 줄 확인
#   bash experiments/run_step29_runpod.sh fetch  <IP> <PORT>   # 결과 (ft-D1, ft-D4 임베딩과 리포트, 로그) 받아오기
# 받은 뒤 RunPod 에서 파드를 Stop → Terminate 하세요 (켜 두면 계속 과금).
# 변형 하나만: VARIANTS=D1 bash experiments/run_step29_runpod.sh start <IP> <PORT>
# GPU 메모리 부족 (OOM) 이면: MINI_BATCH=8 bash experiments/run_step29_runpod.sh start <IP> <PORT>
set -euo pipefail

cmd=${1:?"upload|start|status|fetch"}; IP=${2:?IP}; PORT=${3:?PORT}
VARIANTS=${VARIANTS:-D1,D4}
REMOTE=/workspace/finmatch
SSH=(ssh -p "$PORT" -o StrictHostKeyChecking=accept-new "root@$IP")
cd "$(dirname "$0")/.."            # 저장소 루트

FILES=(
  evaluation/evaluation.py
  experiments/step8_finetune.py experiments/step10_variants.py experiments/step21_denoise.py
  experiments/step7_aux_eval.py experiments/step4_types.py experiments/step4_type_map.json experiments/requirements_pod.txt
  experiments/splits/train_ids.txt experiments/splits/dev_ids.txt
  experiments/out/candidates_baseline_validation.jsonl experiments/out/denoise_llm.jsonl
  experiments/out/embeddings/bge-m3-ft/corpus.npy experiments/out/embeddings/bge-m3-ft/validation.npy
  data/processed/v3/corpus.jsonl data/processed/v3/validation.jsonl data/processed/v3/test.jsonl
)

case "$cmd" in
upload)
  for f in "${FILES[@]}"; do [[ -f $f ]] || { echo "없는 파일: $f"; exit 1; }; done
  "${SSH[@]}" "mkdir -p $REMOTE/{evaluation,experiments/splits,experiments/out/embeddings/bge-m3-ft,data/processed/v3}"
  for f in "${FILES[@]}"; do
    scp -q -P "$PORT" "$f" "root@$IP:$REMOTE/$f" && echo "올림 $f"
  done
  n=$("${SSH[@]}" "find $REMOTE -type f | wc -l")
  echo "파드의 파일 수: $n (기대 ${#FILES[@]})"
  ;;
start)
  extra=""; [[ -n ${MINI_BATCH:-} ]] && extra="--mini-batch $MINI_BATCH"
  # 시스템 파이썬이 pip 설치를 막는 이미지 (PEP 668) 가 있어서 가상환경을 쓴다. 템플릿에 torch 가 있으면 그대로 쓰도록 --system-site-packages.
  "${SSH[@]}" "set -e; cd $REMOTE
    [ -x .venv/bin/python ] || python3 -m venv --system-site-packages .venv
    .venv/bin/pip install -q -U pip
    .venv/bin/pip install -q -r experiments/requirements_pod.txt
    .venv/bin/python -c 'import torch; assert torch.cuda.is_available(), \"CUDA 를 못 찾음\"; print(\"torch\", torch.__version__, torch.cuda.get_device_name(0))'
    nohup .venv/bin/python -u experiments/step10_variants.py --variants $VARIANTS $extra > d29.log 2>&1 &
    sleep 20; echo '--- 로그 첫 줄 ---'; head -5 d29.log
    echo 학습 시작: 변형 $VARIANTS, 로그 $REMOTE/d29.log"
  echo "진행 확인: bash experiments/run_step29_runpod.sh status $IP $PORT"
  ;;
status)
  "${SSH[@]}" "cd $REMOTE && echo '--- 정제 통계 ---' && grep -E '정제:|best|에폭|실패' d29.log | tail -20; echo '--- 로그 끝 ---'; tail -5 d29.log; echo '--- 리포트 ---'; ls experiments/out/finetune_ft-D*_report.json 2>/dev/null || echo 아직 없음; pgrep -f step10_variants >/dev/null && echo '상태: 학습 중' || echo '상태: 끝남 (또는 멈춤)'"
  ;;
fetch)
  mkdir -p experiments/out/embeddings
  IFS=, read -ra vs <<< "$VARIANTS"
  for v in "${vs[@]}"; do
    scp -q -P "$PORT" -r "root@$IP:$REMOTE/experiments/out/embeddings/ft-$v" experiments/out/embeddings/ && echo "받음 ft-$v 임베딩"
    scp -q -P "$PORT" "root@$IP:$REMOTE/experiments/out/finetune_ft-${v}_report.json" experiments/out/ && echo "받음 ft-$v 리포트"
  done
  scp -q -P "$PORT" "root@$IP:$REMOTE/d29.log" experiments/out/step29_runpod.log && echo "받음 로그 → experiments/out/step29_runpod.log"
  echo "이제 RunPod 에서 파드를 Stop → Terminate 하세요."
  ;;
*) echo "upload|start|status|fetch 중 하나"; exit 1 ;;
esac
