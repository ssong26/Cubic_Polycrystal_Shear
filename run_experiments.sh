#!/bin/sh
# Floating-point experiments, not part of the proofs. About four minutes.
set -e
cd "$(dirname "$0")"
mkdir -p outputs
for k in cubic_min_shear second_order_check finite_bound levels levels4 second_order_search; do
  python3 experiments/$k.py > outputs/$k.txt
done
