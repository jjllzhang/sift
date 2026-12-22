#!/bin/sh
set -eu
export PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")"
python3 data/check.py
python3 bench/floor.py
python3 bench/higher.py
python3 bench/minimum.py > /dev/null
python3 bench/compare.py > bench/matched.txt
python3 bench/dkt.py > bench/dkt.txt
python3 bench/examples.py > bench/examples.txt
cat bench/examples.txt
python3 bench/recheck.py
