#!/usr/bin/env bash
# RAG 용 최종 임베딩 모델 다시 학습 (맥북에서 실행). 이번에는 모델 파일까지 받아온다.
#
# 설정은 기존 ft-final-C 와 같다 (finetune_ft-final-C_report.json 의 args):
#   KURE-v1 에서 시작, validation 6,400개 전부, 어려운 부정 예시 2개 (ft-C 임베딩 상위 후보 + TF-IDF 후보),
#   3 에폭, 배치 64 (조각 16), lr 1e-5, 최대 길이 512, 시드 0. test 는 학습에 쓰지 않는다.
# 기존 ft-final-C 임베딩을 덮어쓰지 않도록 이름은 ft-final-C2.
# GPU 학습은 같은 시드여도 결과가 조금 달라질 수 있어서, 새 모델로 상품 글 / 질문 임베딩을 다시 만든다 (step8 이 자동으로 함).
#
# 사용 (저장소 루트에서, IP/PORT 는 RunPod Connect 화면의 "SSH over exposed TCP"):
#   bash experiments/run_final_model_runpod.sh upload <IP> <PORT>   # 필요한 파일 올리기 + 개수 확인
#   bash experiments/run_final_model_runpod.sh start  <IP> <PORT>   # 의존성 설치 후 학습을 백그라운드로 시작 (약 40분)
#   bash experiments/run_final_model_runpod.sh status <IP> <PORT>   # 로그 끝부분 확인
#   bash experiments/run_final_model_runpod.sh fetch  <IP> <PORT>   # 임베딩, 리포트, 로그, 모델 파일 받아오기
# 받은 뒤 RunPod 에서 파드를 Stop → Terminate 하세요 (켜 두면 계속 과금).
# GPU 메모리 부족 (OOM) 이면: MINI_BATCH=8 bash experiments/run_final_model_runpod.sh start <IP> <PORT>
set -euo pipefail

cmd=${1:?"upload|start|status|fetch"}; IP=${2:?IP}; PORT=${3:?PORT}
NAME=ft-final-C2
REMOTE=/workspace/finmatch
SSH=(ssh -p "$PORT" -o StrictHostKeyChecking=accept-new "root@$IP")
cd "$(dirname "$0")/.."            # 저장소 루트

FILES=(
  evaluation/evaluation.py
  experiments/step8_finetune.py experiments/requirements_pod.txt
  experiments/splits/train_ids.txt experiments/splits/dev_ids.txt
  experiments/out/candidates_baseline_validation.jsonl
  experiments/out/embeddings/ft-C/corpus.npy experiments/out/embeddings/ft-C/validation.npy
  data/processed/v3/corpus.jsonl data/processed/v3/validation.jsonl data/processed/v3/test.jsonl
)

case "$cmd" in
upload)
  for f in "${FILES[@]}"; do [[ -f $f ]] || { echo "없는 파일: $f"; exit 1; }; done
  "${SSH[@]}" "mkdir -p $REMOTE/{evaluation,experiments/splits,experiments/out/embeddings/ft-C,data/processed/v3}"
  for f in "${FILES[@]}"; do
    scp -q -P "$PORT" "$f" "root@$IP:$REMOTE/$f" && echo "올림 $f"
  done
  n=$("${SSH[@]}" "find $REMOTE -type f -not -path '*/.venv/*' | wc -l")
  echo "파드의 파일 수: $n (기대 ${#FILES[@]})"
  ;;
start)
  extra=""; [[ -n ${MINI_BATCH:-} ]] && extra="--mini-batch $MINI_BATCH"
  "${SSH[@]}" "set -e; cd $REMOTE
    [ -x .venv/bin/python ] || python3 -m venv --system-site-packages .venv
    .venv/bin/pip install -q -U pip
    .venv/bin/pip install -q -r experiments/requirements_pod.txt
    .venv/bin/python -c 'import torch; assert torch.cuda.is_available(), \"CUDA 를 못 찾음\"; print(\"torch\", torch.__version__, torch.cuda.get_device_name(0))'
    nohup .venv/bin/python -u experiments/step8_finetune.py --name $NAME --base nlpai-lab/KURE-v1 \
      --negatives 2 --epochs 3 --corpus-pairs none --mine ft-C --final $extra > final_c2.log 2>&1 &
    sleep 20; echo '--- 로그 첫 줄 ---'; head -5 final_c2.log
    echo 학습 시작: $NAME, 로그 $REMOTE/final_c2.log"
  echo "진행 확인: bash experiments/run_final_model_runpod.sh status $IP $PORT"
  ;;
status)
  "${SSH[@]}" "cd $REMOTE && echo '--- 로그 끝 ---'; tail -8 final_c2.log; echo '--- 결과 ---'; ls experiments/out/finetune_${NAME}_report.json experiments/out/finetune/$NAME/best 2>/dev/null || echo 아직 없음; pgrep -f step8_finetune >/dev/null && echo '상태: 학습 중' || echo '상태: 끝남 (또는 멈춤)'"
  ;;
fetch)
  mkdir -p experiments/out/embeddings experiments/out/models
  scp -q -P "$PORT" -r "root@$IP:$REMOTE/experiments/out/embeddings/$NAME" experiments/out/embeddings/ && echo "받음 $NAME 임베딩 (상품 글, 학습 질문, 평가 질문)"
  scp -q -P "$PORT" "root@$IP:$REMOTE/experiments/out/finetune_${NAME}_report.json" experiments/out/ && echo "받음 리포트"
  scp -q -P "$PORT" "root@$IP:$REMOTE/final_c2.log" experiments/out/${NAME}_runpod.log && echo "받음 로그 → experiments/out/${NAME}_runpod.log"
  scp -q -P "$PORT" -r "root@$IP:$REMOTE/experiments/out/finetune/$NAME/best" "experiments/out/models/$NAME" && echo "받음 모델 → experiments/out/models/$NAME"
  du -sh "experiments/out/models/$NAME"
  echo "이제 RunPod 에서 파드를 Stop → Terminate 하세요."
  ;;
*) echo "upload|start|status|fetch 중 하나"; exit 1 ;;
esac
