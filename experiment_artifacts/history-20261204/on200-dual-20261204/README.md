# Baseline + Actor Reset ON200, two workers

Slurm step `262498.2` completed on December 4, 2026 at 17:43:42 China Standard Time after 1 h 57 min 42 s. Both workers passed validation. The merged output covers all 200 unique ObjectNav minival tasks and restores the frozen task order.

| Worker | Episodes | Successes | Success rate | Total safety cost | Mean safety cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 100 | 85 | 85.0% | 157 | 1.570 |
| 1 | 100 | 82 | 82.0% | 99 | 0.990 |
| Overall | 200 | 167 | 83.5% | 256 | 1.280 |

The run used the original `safe_objnav.pt` checkpoint, seed 123, stochastic actions, test augmentation, and Actor reset at episode boundaries. Two Tesla V100-SXM2 32GB GPUs each ran one worker. Workers received alternating tasks from the frozen order after shuffling. Each worker had its own episode and random-number sequence.

The recorded cost totals are 11 danger, 46 corner, 162 blind, 1 fragile, and 36 critical. Subtracting the recorded corner component gives a mean cost of 1.050. The two archived single-worker ON200 runs have means of 1.940 and 2.120 using the original scores, and 1.085 and 0.945 after subtracting the recorded corner component. This is a descriptive comparison across worker protocols. [Single-worker results](../README.md#objectnav-checkpoint-comparison)

- [Aggregate summary](SUMMARY.json) contains the result over all 200 tasks.
- [Episode results](episode_metrics.csv) preserve the original merged export. Its `episode_order` is local to each worker. CSV row order follows the shared task sequence.
- [Task order](TASK_ORDER.csv) records global order, original row index, task-spec hash, and assigned worker.
- [Run configuration](RUN_CONFIGURATION.json) records checkpoint, inputs, evaluation source hashes, and per-worker validation. The GPU logger equivalence field is `NOT_RUN`.

The original evaluation directory retains the action tensors, KV cache boundary records, and videos.
