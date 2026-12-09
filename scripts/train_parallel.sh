#!/bin/bash
# Train every condition with several processes sharing the queue, as the article's runs did: LSTM processes on the
# GPU and ODE processes on the CPU (one thread each); when the LSTM processes finish, more ODE processes start. Each
# run is claimed with a lock file, so it is trained once. Extra arguments go to every `train` command, e.g.
#
#     bash scripts/train_parallel.sh                       # every condition, default seeds
#     bash scripts/train_parallel.sh --article-seeds       # only the seeds of the article
#     LSTM_WORKERS=2 ODE_WORKERS=4 bash scripts/train_parallel.sh --conditions matched,general
#
# After a crash or a restart: delete outputs/runs/**/*.lock (with no training process running) and launch again;
# every run resumes from its last epoch. Logs go to outputs/logs/.
set -u
cd "$(dirname "$0")/.." || exit 1
PY=${PYTHON:-python}
LSTM_WORKERS=${LSTM_WORKERS:-3}
ODE_WORKERS=${ODE_WORKERS:-6}
ODE_EXTRA=${ODE_EXTRA:-3}            # ODE processes added when the LSTM processes are done
L=outputs/logs
mkdir -p "$L"
lstm=""
for w in $(seq 1 "$LSTM_WORKERS"); do
  $PY -u -m distloss train --student lstm "$@" > "$L/lstm_w$w.log" 2>&1 &
  lstm="$lstm $!"
  sleep 10
done
for w in $(seq 1 "$ODE_WORKERS"); do
  CUDA_VISIBLE_DEVICES=-1 $PY -u -m distloss train --student ode --device cpu --threads 1 "$@" > "$L/ode_w$w.log" 2>&1 &
  sleep 10
done
[ -n "$lstm" ] && wait $lstm
for w in $(seq $((ODE_WORKERS + 1)) $((ODE_WORKERS + ODE_EXTRA))); do
  CUDA_VISIBLE_DEVICES=-1 $PY -u -m distloss train --student ode --device cpu --threads 1 "$@" > "$L/ode_w$w.log" 2>&1 &
  sleep 10
done
wait
echo "training finished; score the students with: $PY -m distloss evaluate"
