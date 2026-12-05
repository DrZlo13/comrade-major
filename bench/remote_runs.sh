#!/bin/sh
# Bench matrix on dmz-edge, inside the asr-bench:tmp container.
set -e
cd /bench
run() { /usr/bin/time -f "$2 maxrss_kb=%M wall_s=%e" python bench/run_onnx.py "$@" 2>&1 | grep -E "maxrss|done$" | grep -v " done$" || true; }
for v in int8 fp32; do
  run models/v4_rnnt/$v edge_v4_${v}_t4 4 0 160 320 640
  run models/v4_rnnt/$v edge_v4_${v}_t2 2 0 320
done
# two concurrent sessions, 2 threads each
for v in int8 fp32; do
  run models/v4_rnnt/$v edge_v4_${v}_t2_par_a 2 0 320 &
  run models/v4_rnnt/$v edge_v4_${v}_t2_par_b 2 0 320
  wait
done
