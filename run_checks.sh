#!/bin/sh
# Exact computations that belong to the proofs. Less than two minutes.
set -e
cd "$(dirname "$0")"
mkdir -p outputs
for k in 1 2 3; do
  python3 checks/theorem$k.py > outputs/theorem$k.txt
  tail -n 1 outputs/theorem$k.txt
done
