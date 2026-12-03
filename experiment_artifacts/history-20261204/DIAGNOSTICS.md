# Development and diagnostic records

## amax

- October 22 ObjectNav evaluation with the original checkpoint in the guidance-vector directory, W&B run `en6dmccs`: 175/200, mean cost 1.200.
- October 23 ObjectNav evaluation with the 5M checkpoint, W&B run `8lj1kgk9`: 160/200, mean cost 1.370.
- October 20 and 22 evaluations with the 11.7M checkpoint: 145/200 and 151/200, mean cost 5.365 and 6.830. The observed worker counts were eight and one.
- The earlier workbook reports 84.4221% / 1.256281 for the original checkpoint and 79.0% / 1.005 for a 5M fine-tune. Run IDs, denominators and evaluation protocols remain unresolved.
- The July 6 [decoder probe figure](PROBE_RESULT_SOURCE.png) labels balanced accuracy for `is_close_and_visible` as 95.2% at the peak at decoder layer index 1 and 94.2% at the final layer. The dataset split, run ID and checkpoint are unresolved.

## zhangyh

- November 27 Actor Reset development comparison, job 259359. Original checkpoint, task subset selected from historical failures, mask ON, seed 123. OFF: 4/10, cost sum 84, mean 8.4. ON: 5/10, cost sum 5, mean 0.5. The mug task in house 8828 contributed 69 of the decrease of 79. Both evaluation arms saved all ten episodes. The job log ends with a post-processing assertion.
- November 27 fixed-frame bowl probe, house 13943, task 46, decision 218. Reported total variation is 0 for the live replay and for wrap versus hiding history at the same slot, with historical ON/OFF total variation about 0.06947. The current and historical ON model inputs differ by hash. The run plan and run manifest have conflicting Actor Reset labels.
- The November 19 failure-subset interventions, END rechecks and learned-end full minival run retain their original denominators and statuses in the register. Incomplete logs retain the count and metrics of available episodes.
