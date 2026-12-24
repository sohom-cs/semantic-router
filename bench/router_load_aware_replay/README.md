# CPU replay of the `load_aware` measurements (#6871)

`replay.go` compares placement rules for the replicas of one model without GPUs. It replays the sessions of the
[#6871 record](https://github.com/WUKUNTAI-0211/semantic-router/tree/issue-6871-load-aware-measurement/bench/router_load_aware)
in a closed loop, as the tester did, and picks a replica for each turn as the Router does. It needs Go 1.22 or later and
no module.

```bash
go run bench/router_load_aware_replay/replay.go                                   # two replicas, a GPU each
go run bench/router_load_aware_replay/replay.go -bypass 8                         # 8 requests bypass the Router, on replica 1
go run bench/router_load_aware_replay/replay.go -replicas 4 -users 28
go run bench/router_load_aware_replay/replay.go -shared-gpu -in-order             # one GPU, as in the record
```

## Policies

- `least_request`: two random replicas, the one with fewer Router requests in flight.
- `load_aware` (#4986): the lowest sum of the engine's waiting requests at the last scrape (every 2 s) and the
  Router's requests in flight.
- `keep, gap <= N`: `load_aware`, but a session stays on its last replica while that one's score is at most N above
  the lowest.
- `keep, gap*Nk <= lost`: it stays while N thousand tokens per request of the gap are not more than the tokens the
  move would compute again.

The first two draw random numbers as #4986's pickers do. The same replay inside `pkg/upstream`, calling those pickers
(687afbf4), gave the same numbers.

## Model

`sessions.json` holds the 359 sessions (503 turns) of the record's longest arm: prompt tokens, the tokens of them that
repeat the session's own prefix, answer tokens and think time.

An engine step decodes one token for every request past its prompt and prefills up to 8,192 tokens in total. It takes
4 ms, plus 1 s per 8,000 prompt tokens, plus 0.5 µs per token the decoded requests attend to. A replica runs 4 requests
and holds 224,695 tokens, the 24 GiB of the record. The end of the least recently used prefix is evicted first.

Three rates, the step budget and the number of users were fitted to the four arms of the record:

| Arm, one shared GPU | | TTFT p50 | TTFT p90 | requests |
| --- | --- | ---: | ---: | ---: |
| uniform, `least_request` | measured | 5.2 s | 39.3 s | 488 |
| | replay | 6.1 s | 37.0 s | 512 |
| uniform, `load_aware` | measured | 6.0 s | 31.1 s | 486 |
| | replay | 5.7 s | 32.1 s | 525 |
| uneven, `least_request` | measured | 5.2 s | 85.6 s | 393 |
| | replay | 8.3 s | 75.8 s | 395 |
| uneven, `load_aware` | measured | 21.9 s | 66.2 s | 364 |
| | replay | 16.7 s | 63.2 s | 388 |

Measured is the mean of the two runs. The p90 is within 12%, and the median of the uneven arms is off by 3 to 5 s.

## Results

Medians over 60 runs, each from another place in the workload, with a GPU per replica. The change is the median of the
paired runs against `load_aware`.

| Balanced load | 2 replicas, mean TTFT | | prefix served | 4 replicas, mean TTFT | | prefix served |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `least_request` | 5.3 s | +19% | 58% | 5.9 s | +28% | 34% |
| `load_aware` | 4.5 s |  | 59% | 4.6 s |  | 34% |
| keep, gap <= 2 | 4.0 s | -11% | 85% | 3.8 s | -18% | 79% |
| keep, gap <= 4 | 3.9 s | -12% | 89% | 3.6 s | -22% | 87% |
| keep, always | 3.9 s | -13% | 91% | 3.6 s | -22% | 90% |
| keep, gap*4k <= lost | 3.9 s | -13% | 90% | 3.6 s | -22% | 89% |
| keep, gap*8k <= lost | 4.0 s | -12% | 86% | 3.7 s | -19% | 81% |

| 8 requests bypass the Router, on replica 1 | 2 replicas, mean TTFT | | prefix served | 4 replicas, mean TTFT | | prefix served |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `least_request` | 13.9 s | +8% | 59% | 9.7 s | +16% | 35% |
| `load_aware` | 12.9 s |  | 60% | 8.3 s |  | 36% |
| keep, gap <= 2 | 13.0 s | +1% | 83% | 7.7 s | -9% | 78% |
| keep, gap <= 4 | 13.1 s | +1% | 86% | 7.5 s | -10% | 86% |
| keep, always | 13.0 s | +1% | 87% | 7.4 s | -12% | 89% |
| keep, gap*4k <= lost | 13.1 s | +3% | 86% | 7.5 s | -10% | 87% |
| keep, gap*8k <= lost | 13.1 s | +2% | 82% | 7.6 s | -9% | 80% |

- `load_aware` does not see the session. With four replicas a turn finds its prefix about every third time.
- Keeping the session pays off more with more replicas. With two, one of them busy with other work, it changes nothing.
  With eight and 56 users (20 runs), a limit of four requests cuts the mean TTFT by 26%, and by 20% with the bypass load.
- A limit of four requests does as well as weighing the tokens a move would compute again, within two points. That also
  holds when the sessions differ in size (`-small-every 2 -large-every 3 -kv 900000`), and when the bypass load comes and
  goes (`-bypass 8 -from 400 -until 800`).
- With prefill at 6,000 to 15,000 tokens/s, the gain with two replicas and balanced load is between 5 and 15% (gap of 2).
- In the record's uneven arms vLLM counted hits on about 68% of the reusable prefix under both policies. So lost cache is
  not what raised the median TTFT of `load_aware` there.

## Limits

- It is a model. A recommendation needs the arms on separate GPUs.
- The record stops at 32k tokens. Only a fifth of its requests repeat a prefix, and the median request has 448
  prompt tokens, so its median TTFT is mostly queueing.
- A session has at most 11 turns, so none has to leave a busy replica for long. That "always" does as well as a limit
  says little about longer sessions.
- Prefixes shared between sessions, preemption and speculative decoding are left out.
