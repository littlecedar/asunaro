#!/bin/bash
# Chunk re-sweep on the current build: gate each config (32 new tokens), then three
# timed prefill runs (1 new token) with peak RSS. Aborts rather than overlapping
# another GPU job on the shared node.
M=/mnt/beegfs/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/c9d028302cd0f035fdf8e7e91f089a4ce94d2195/model-00001-of-00001.safetensors
OUT=/tmp/sweep3.csv
: > $OUT

busy() {  # wait up to 90 s for another job to clear, then give up
  for i in $(seq 1 30); do
    if ! nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -q .; then
      sleep 1
      nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -q . || return 1
    fi
    sleep 3
  done
  return 0
}

run() {  # prompt max-new chunk
  docker exec asubuild bash -lc \
    "cd /work && ./build/asunaro --model $M --manifest build/manifest.txt --tokens oracle/$1.txt --ctx 8192 --max-new $2 --chunk $3"
}

for spec in "prompt_1k 256" "prompt_1k 512" "prompt_1k 1024" "prompt_1k 2048" \
            "prompt_8k 256" "prompt_8k 512" "prompt_8k 1024" "prompt_8k 2048"; do
  set -- $spec
  P=$1; C=$2
  if busy; then echo "BUSY before gate $P chunk $C" >> $OUT; exit 3; fi
  run "$P" 32 "$C" > /tmp/g.out 2>/dev/null
  g=$(grep continuation /tmp/g.out | md5sum | cut -c1-8)
  for i in 1 2 3; do
    if busy; then echo "BUSY before run $P chunk $C rep $i" >> $OUT; exit 3; fi
    t0=$SECONDS
    run "$P" 1 "$C" > /tmp/t.out 2>/dev/null
    wall=$((SECONDS - t0))
    toks=$(grep -oE 'prefill [0-9.]+ tok in [0-9.]+ s \([0-9.]+ tok/s\)' /tmp/t.out | sed -E 's/prefill (.*) tok in .*/\1/')
    secs=$(grep -oE 'in [0-9.]+ s' /tmp/t.out | head -1 | tr -d 'in s')
    rate=$(grep -oE '\([0-9.]+ tok/s\)' /tmp/t.out | head -1 | tr -d '()')
    echo "$P,$C,$g,$toks,$secs,$wall,$rate,$(date -u +%H:%M:%S)" >> $OUT
  done
done
echo DONE >> $OUT
