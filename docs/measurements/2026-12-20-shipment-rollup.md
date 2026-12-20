# Shipment rollup: measurements

This document answers the next experiment of issue #63: is fusing one filter with six grouped sums worth a planner rewrite?
A scratch whole-array kernel that checks the filter before any arithmetic and returns the 36 sums as one `i64` array runs at 0.80 to 1.11 times a fused scalar Rust loop, by median per run, across four runs on `x86-64-v3` and `x86-64-v4`.
Both prepared plans take 4.30 to 8.97 times the scalar loop, so the fused kernel is 0.12 to 0.26 times the time of the compact plan, a ratio of medians from the same run.
The issue's finding that the discard-bucket plan beats the compact plan did not reproduce here: the paired discard/compact median ranges from 0.835 to 1.195, and the sign changes between runs.
Fusion of this shape is the measured lever, and the open semantic question is the arithmetic of rejected rows, which the section on follow-ups lists.

## Setup

| Item | Value |
|---|---|
| CPU | AMD Ryzen AI MAX+ 395 (Zen 5, 32 logical CPUs), AVX2 and AVX-512 |
| Frequency scaling | boost off, governor `powersave`, 3.0 GHz under load (user-reported in earlier records, not re-checked, the sandbox cannot read cpufreq) |
| Profile | release (LTO, `codegen-units = 4`), `CARGO_INCREMENTAL=0` |
| Harness | `benches/shipment.rs`, 11 blocks per size, 22 executions per variant and block at 150,000 rows and 8 at 1,000,000 |
| Plans | prepared with `Backend::Intrinsics` on the ISA that `VERKEHRT_SHIPMENT_ISA` names, default tiling, sharing, selective evaluation and reduction fusion |
| Scalar loop | compiled for the baseline target of the bench binary, so it runs the same code in every run |
| Fused kernel | a spike branch only, see below. It is a `WholeBody` registered with `KernelImpl::whole`, so its `x86-64-v3` and `x86-64-v4` entries are the portable loop compiled under each ISA's target features |

The fixture ports `generate-shipments.rex` from correxxt at `f2774fae` row for row, with (flag, state) encoded as the dense group id of the issue.
`day <= 270` selects 110,960 of 150,000 rows and 739,729 of 1,000,000, the counts the issue gives.
Before timing, the harness checks every variant against a plain loop that follows `shipments.sql` with checked arithmetic, so every variant returns the exact 36 values and none of them overflows on this fixture.
SQLite was not run, because it is not installed on this host, and this record does not compare against the issue's SQLite output.
Times cover execution and result materialization, not fixture generation, column loading or preparation.

Variants alternate within each block, and the order rotates by one each block.
The report gives each variant's median block time and the median and range of its per-block ratio to the scalar loop.
The ranges are paired ratios, not confidence intervals.
The 1-minute load was 3.98 to 6.10 during the runs, because other work shares the host.

### The fused kernel

The fused variant calls `shipment_rollup(day, grp, units, cents, disc, tax, 270, 6)`, a named builtin that exists only on the spike branch `spike/shipment-rollup` and is not part of this change.
Its loop tests `day[i] <= limit`, and only for a selected row it checks the group id, computes `net = cents * (10000 - disc)` and `net * (10000 + tax)`, and adds the six fields to that group's accumulator.
Kernels in Verkehrt are patterns over the language's primitives, and no expression of the language yields the 36 values without tuples, so a mergeable version needs a planner rewrite across six outputs rather than a named kernel.
The evidence files contain the `fused` rows because they were recorded on the spike branch, whose benchmark adds that variant to the three of this change.

### Evidence files

All files are in `2026-12-20-shipment-rollup/`, and each records the 1-minute load at its start and end.

* `trace.txt`: one untimed run per plan with `VERKEHRT_SHIPMENT_TRACE=1`, which prints each plan and one trace line per kernel. These are first executions and include page faults.
* `bench-v4-a.txt` and `bench-v4-b.txt`: two full runs with the plans on `x86-64-v4`.
* `bench-v3-a.txt` and `bench-v3-b.txt`: two full runs with the plans on `x86-64-v3`, interleaved with the v4 runs in the order v4-a, v3-a, v4-b, v3-b.

## The plans

The compact plan compresses the group ids and the four measures with five `compress_i64` calls, then runs `histogram` and five `reduce_into_add_i64` calls with six buckets.
The discard plan computes the bucket with `select_i64 (le_i64 day 270) grp 6`, runs `histogram` and five `reduce_into_add_i64` calls with seven buckets over all rows, and slices six buckets from each.
Both plans compute `net` once and read it from two reductions. The compact plan runs 16 kernels per execution, ten of them over the 110,960 or 739,729 selected rows, and the discard plan runs 12 kernels over all rows, besides two length checks and six slices of seven rows, per `trace.txt`.
The fused plan is one `shipment_rollup` call, which reads 48 bytes per row and writes 288 bytes in total.

## Results

Median block times in ms, and in parentheses the median per-block ratio to the scalar loop of the same run.

| Run | Rows | Scalar loop | Compact | Discard | Fused |
|---|---:|---:|---:|---:|---:|
| v4-a | 150,000 | 0.221 | 0.949 (4.30) | 1.131 (5.14) | 0.245 (1.11) |
| v4-b | 150,000 | 0.224 | 1.770 (7.92) | 1.597 (7.09) | 0.247 (1.10) |
| v3-a | 150,000 | 0.220 | 1.977 (8.97) | 1.653 (7.49) | 0.236 (1.07) |
| v3-b | 150,000 | 0.219 | 1.615 (7.38) | 1.534 (6.99) | 0.233 (1.06) |
| v4-a | 1,000,000 | 1.597 | 9.633 (6.05) | 9.771 (6.09) | 1.742 (1.09) |
| v4-b | 1,000,000 | 1.619 | 9.903 (6.13) | 9.656 (5.88) | 1.750 (1.08) |
| v3-a | 1,000,000 | 2.151 | 10.726 (5.00) | 9.832 (4.59) | 1.722 (0.80) |
| v3-b | 1,000,000 | 1.775 | 10.820 (6.09) | 9.839 (5.56) | 1.719 (0.97) |

The fused kernel is the most stable variant: 0.233 to 0.247 ms at 150,000 rows and 1.719 to 1.750 ms at 1,000,000 across all four runs.
The plans vary more, the compact plan from 0.949 to 1.977 ms at 150,000 rows, and this record did not find the cause.
The fused ratios below 1 come from the two v3 runs at 1,000,000 rows, where the scalar loop took 2.151 and 1.775 ms against 1.597 and 1.619 ms in the v4 runs.
The scalar loop runs the same code in every run, so that change is run-to-run variation on the host and not an effect of the plans' ISA, and the fused kernel's times at that size do not show it.
Without those two runs, the fused kernel takes 1.06 to 1.11 times the scalar loop.

The ratio of the fused kernel's median to the compact plan's is 0.140 to 0.258 on v4 and 0.119 to 0.161 on v3, and to the discard plan's 0.155 to 0.217 on v4 and 0.143 to 0.175 on v3.
These are ratios of medians from the same run, not paired per-block ratios, because the harness pairs every variant with the scalar loop only.

### Discard against compact

Paired per-block ratio of the discard plan to the compact plan, median and range.

| Run | 150,000 rows | 1,000,000 rows |
|---|---|---|
| v4-a | 1.195 (1.029 to 1.271) | 1.010 (0.990 to 1.029) |
| v4-b | 0.876 (0.828 to 1.038) | 0.973 (0.920 to 1.023) |
| v3-a | 0.835 (0.791 to 0.856) | 0.920 (0.903 to 0.952) |
| v3-b | 0.947 (0.931 to 0.967) | 0.908 (0.881 to 0.967) |

The issue reports 0.557 at 150,000 rows and 0.693 at 1,000,000, with the discard plan faster in all 11 blocks.
Here the discard plan is slower in v4-a at 150,000 rows in every block, and in the other runs its median is at most 17% faster, so the gain the issue reports does not reproduce on this host.
The issue's absolute times are also about three times this record's for the plans (4.507 against 0.949 to 1.977 ms for the compact plan at 150,000 rows), and its host and load are not known here, so this record cannot say which difference explains the other.

## Follow-ups

A planner rewrite that produces this kernel from the six reductions has to keep the semantics of the unfused plans.
The fused loop skips the arithmetic of rejected rows, which the compact plan also does, but the discard plan multiplies every row, so a rejected row can overflow there and not in the fused loop, and the issue asks for a guard on rejected-row arithmetic before any broader rewrite.
Wrapping arithmetic makes that difference invisible on this fixture, and a kernel that reports overflow as an error would make it observable.
The issue's remaining experiments, a sweep over selectivity and one over group cardinality, are not part of this record.
Issue #30 (maps into a reduction), #10 (same-pass key validation) and #53 (register-resident chains) are the related work the issue names.
