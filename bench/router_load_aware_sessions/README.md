# load_aware that keeps sessions (#6871)

An experiment, not meant for main. This branch is #4986's head `d64bdeeb5` plus one option for its `load_aware`, read
from `SR_LOAD_AWARE_KEEP_SESSION`:

| Value | What `load_aware` does |
| --- | --- |
| unset | the same as in #4986 |
| `4` | a session stays on the replica of its last request while that replica scores at most 4 above the lightest one, and moves to the lightest one otherwise |
| `1000000` | a session stays while its replica is healthy ("keep, always" in the replay) |

The score is the one of #4986: the engine's queue plus the Router's own requests in flight. The session is the
`X-Session-ID` header, which kv-cache-tester sends with every request. The first request of a session, a retry and a
pick without fresh telemetry work as in #4986.

## Run

One binary serves every arm. The scripts are those of
[issue-6871-load-aware-measurement](https://github.com/WUKUNTAI-0211/semantic-router/tree/issue-6871-load-aware-measurement/bench/router_load_aware),
unchanged:

```bash
# in this branch
(cd src/semantic-router && go build -o /tmp/router-6871 ./cmd/)

# in bench/router_load_aware of that branch, after its setup.sh
export ROUTER=/tmp/router-6871
for r in 1 2; do
  for load in uniform uneven; do
    TAG=r$r ./run_arm.sh least_request $load
    TAG=r$r ./run_arm.sh load_aware $load
    for keep in 4 1000000; do
      TAG=r$r-keep$keep SR_LOAD_AWARE_KEEP_SESSION=$keep ./run_arm.sh load_aware $load
    done
  done
done
work/venv/bin/python report.py results/*
```

`GPU_1`, `GPU_2`, `VLLM_MEM_ARGS`, `MAX_NUM_SEQS` and the bypass load are set as that README says.

The replay behind the `4` had `MAX_NUM_SEQS=4`. With a higher value, add an arm with the limit at that value, for example
`for keep in 4 16 1000000` for 16: the score also counts running requests.

## What to compare

The `picks` column of `report.py` gets two more outcomes:

- `session_kept`: the session stayed, although another replica was lighter.
- `session_moved`: the session left its replica.

If `session_moved` stays near zero with `4`, that arm and "keep, always" are the same policy under this load, and the
limit cannot be judged. The other number to look at is the prefix hits of each replica (`replica1.metrics` and
`replica2.metrics`): that is what a session that stays should improve.

The replay on [bench/load-aware-session-replay](https://github.com/sohom-cs/semantic-router/tree/bench/load-aware-session-replay/bench/router_load_aware_replay)
predicts a mean TTFT of 3.9 s for `4` against 4.5 s for plain `load_aware` under uniform load with two replicas, and no
gain when one replica also serves requests that bypass the Router. It is a model, fitted to one GB10.
