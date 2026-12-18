# Round 5 progress

Plan and rule: `PLAN_R5.md`. Decision entry: DECISIONS.md D-2026-12-18-2.

## Submitted (2026-12-18)

| Job | Id | Depends on | Script | Results |
|---|---|---|---|---|
| CPU pytest suite | 19136536 (`experiments/.r5_tests_id`) | none | `batch_slurm_tests_cpu.sh` | `experiments/logs/pytest_cpu.out` |
| Smoke (r5_smoke, frozen only) | 19136537 (`experiments/.r5_smoke_id`) | none | `batch_r3_smoke.sh` with `SMOKE_CFG=configs/r5_smoke.yaml` | `experiments/results/r5_smoke/`, `logs/r5_smoke.out` |
| F1 / F1R array (6 runs, %4) | 19136538 (`experiments/.r5_array_id`) | afterok smoke | `batch_r5.sh` | `experiments/results/r5_{F1,F1R}_s{42,43,44}/`, `logs/r5_<task>.out` |
| Tables + verdict | 19136539 (`experiments/.r5_table_id`) | afterany array | `batch_r5_table.sh` | `results/R5_TABLE_{A,C}.*`, `R5_TABLE_R_{A,C}.*`, `R5_VERDICT.{md,csv}`, `R5_CONVERGENCE.csv` |
| Short records, entry re-scored with tiling | 19136540 (`experiments/.r5_short_id`) | afterok tests | `batch_r5_short.sh` | `results/entry_final_r3_tile/`, `results/SHORT_RECORDS.{md,csv}`, `SHORT_RECORDS_subset.csv` |

`results/SHORT_RECORDS.*` already exists from a local run without the tile rows (pad only); the short-record job
rewrites it with them.

## When they finish

1. Check `logs/pytest_cpu.out` (`PYTEST_RC=0`) and `logs/r5_smoke.out` ("round-3 smoke passed", "frozen encoder
   only"). If the tests fail, the short-record job never starts; if the smoke fails, the array never starts.
2. The table job is already chained (afterany on the array). Read `results/R5_VERDICT.md`: verdict per comparison
   (seed mean and ensemble) and the convergence table; if any run did not finish, rerun that task and then
   `sbatch experiments/batch_r5_table.sh`.
3. Read `results/SHORT_RECORDS.md` (sensitive / insensitive per PLAN_R5 section 3).
4. **Next step (not done here):** hook R5 into the paper: `paper/make_assets.py` needs a table/number hookup for
   `R5_VERDICT.csv`, `R5_TABLE_A.csv` and `SHORT_RECORDS.csv`, then `python paper/make_assets.py` and the text in
   `paper/main.tex` (the two "not tested" sentences).
