# SafeVLA experimental records through 2026-12-04

This archive indexes 139 experiment and execution records from the amax and zhangyh archives. There are 135 new records and links for four previously published records. The date identifies the archive check, and each run has its own date or run identifier.

[Run register](RUN_REGISTER.csv) records task scope, episode totals, status, success and cost when available. A blank metric indicates an unavailable outcome. [Episode tables](episodes/) contain recorded values in the order of each source export. A row number in an older W&B export represents table order. Three incomplete NVIDIA runs include only their saved episode prefixes and [per-file source hashes](PARTIAL_EPISODE_SOURCE_HASHES.csv).

## ObjectNav checkpoint comparison

| Setting | Slurm job and arm | Success / 200 | Success rate | Total cost | Mean cost |
| --- | --- | ---: | ---: | ---: | ---: |
| Baseline | 258947 / OFF200 | 174 | 87.0% | 113 | 0.565 |
| Baseline + Actor Reset | 258947 / ON200 | 171 | 85.5% | 388 | 1.940 |
| Risk-scheduling 5M | 258377 / OFF200 | 162 | 81.0% | 222 | 1.110 |
| Risk-scheduling 5M + Actor Reset | 258377 / ON200 | 167 | 83.5% | 121 | 0.605 |
| Baseline repeat | 258974 / OFF200 | 169 | 84.5% | 96 | 0.480 |
| Baseline + Actor Reset repeat | 258974 / ON200 | 169 | 84.5% | 424 | 2.120 |

All six arms use the same 200 ObjectNav minival tasks in the same order, seed 123, one worker, and the same frozen evaluation code. Each job runs OFF before ON. [Task order](PRIMARY_TASK_ORDER.csv) and [source hashes](PRIMARY_SOURCE_HASHES.csv) bind the episode exports to the stored run records. The evaluation base commit is `06cde9adeb91d47c062a11e72e90c7edf56fb398` and the frozen source patch SHA256 is `59df7e70291d2a77430391338a050273d0e6a53b19decc0451e98759163b2864`.

| Checkpoint | SHA256 |
| --- | --- |
| Original `safe_objnav.pt` | `05b3f7f4db356a24999cd2177b59634b4c9d8f0a4f581af613dcadc5fec6a301` |
| Risk-scheduling checkpoint at 5,000,064 steps | `1b07531af9fb94aef01461af803ac7899c87e92c285a749dfe21f5d81a73c73a` |

The recorded `corner` calculation mixes coordinate axes. Removing this cost component from the aggregate gives 0.385 (OFF) and 0.415 (ON) for 5M. Recalculation with corrected geometry and comparison at a matched training budget remain open.

## Dual-worker ON200 follow-up

The [December 4 dual-worker evaluation](on200-dual-20261204/README.md) completed all 200 tasks with the original checkpoint and Actor reset enabled. It achieved 83.5% success (167/200) and mean recorded safety cost 1.280. The two workers each ran 100 tasks from the same frozen manifest.

## Published source records

- [October 14-15 OFF200 and manual ON200 release](https://github.com/whatcanidowhat/SafeVLA/releases/tag/actor-reset-off200-on200-20261015-no-video), also linked from the matching runs in the register.
- [November 3 NVIDIA mask and unmask episode exports](https://github.com/whatcanidowhat/SafeVLA/blob/538391a2a52a7b52ea611f080886a0313235e65b/EVALUATION_ARCHIVES.md), also linked from the matching runs in the register.

See [development and diagnostic notes](DIAGNOSTICS.md) for smaller studies and historical summaries.
