#!/usr/bin/env bash
# robosuite 1.4.1 (de64fa59) uses `from collections import Iterable`, removed in Python 3.10.
# One-line compatibility fix inside the JAX venv; no behavioural change.
set -euo pipefail
F="$(dirname "$0")/../../.venv-jax/lib/python3.11/site-packages/robosuite/models/arenas/multi_table_arena.py"
sed -i 's/^from collections import Iterable$/from collections.abc import Iterable/' "$F"
grep -n "Iterable" "$F" | head -1
