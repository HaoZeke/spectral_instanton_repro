# Presubmission 11 bench-f: nichols at 200 steps

Arm identifier: `presub11-bench-f-nichols`
Label: `nichols, converged`

This arm is the bench-b i-PI configuration at 150 K with one
change: `total_steps` is 200 instead of 20. A rung that is still
unconverged after 200 steps is recorded as not converged. Every
rule in this file is fixed before any timing run.

## Kept from bench-b

- Optimizer: `nichols`.
- Output: the bench-b `<output>` block, properties stride 1.
  This is not the memory-lean empty output.
- Physics: CBE H + CH4, driver mode `ch4hcbe`, analytic NDER=1
  gradient, central-difference Hessian, step `1e-5` bohr.
- Temperature: 150 K. No thermostat. No timestep.
- Tolerances: energy `5e-6`, force `5e-6`, position `1e-3`.
- `delta` 0.1, `biggest_step` 0.3, Powell updates, `poly`
  acoustic sum rule, final Hessian on.
- Start: `cbe_saddle.npz` on the first rung. A later rung
  continues with `interpolate_instanton` only from a converged
  `RESTART`.
- Ladder: factor 16, 32, ..., 2048. Half-beads are
  `factor * 300 / temperature` (32, 64, ..., 4096).
- Stop the ladder at the first rung within `1e-4` in ln kappa
  of its p2 (`a + b/N^2`) or p4 (`a + b/N^2 + c/N^4`)
  intercept. The comparison is the bench-b strict `<`.
- Force cap: 1,000,000 driver force evaluations.
- Judge reference ln kappa: `11.450226187272166`.
  It is not an independent referee value.
  Note 2026-11-28: the sentence that this is not an
  independent referee value was added after the runs.
  The last sample started 2026-11-27T18:03:38+00:00.
  It changes no threshold. A run meets
  when the absolute error is at most `1e-4`.

The runner builds both inputs from the bench-b generator and
refuses a file whose lines differ by anything other than
`<total_steps>`.

## Changes and stops

- `total_steps` is 200. That is the only input-file change.
- Per-run wall budget: 10 h, which is 36000 s of wall time.
  This number is fixed in this commit, before any sample.
  A run that reaches it stops, keeps the rung in progress,
  and records reason `wall_budget`.
- A run that is killed for memory stops, keeps that rung,
  and records reason `oom`. Cgroup `memory.events` deltas for
  `oom`, `oom_kill`, and `oom_group_kill` are stored.
- Neither stop drops the row. Neither stop is retried.
- The scratch also holds `run-007-stopped`. The runner does
  not create that name, so it is an operator-renamed tree.
  Note 2026-11-26, the day the scored run-007 started
  (`2026-11-26T11:55:45+00:00`): this tree has no sample row,
  its `ipi.out` hashes match no scored run, and it is
  not scored. The deposited records do not order it against
  start, so they do not show whether it is an earlier
  operator stop or a later retry. A deposited wall-budget
  or oom row is not retried. This tree has no row. Either
  way it is unscored and outside the n=3 median. The log
  hashes stay in the summary.

## Sampling

- n = 6 at 150 K for each arm.
- ABBA order against the bench-b spectral arm
  (`bench_cbe_fast.run`): spectral, i-PI, i-PI, spectral,
  repeated through six cycles.
- Serial on one core. The core is 0. `taskset -c 0` wraps
  every sample, and the process sets its own affinity to 0.
- These variables are set to 1: `OMP_NUM_THREADS`,
  `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`,
  `NUMEXPR_NUM_THREADS`.
- i-PI is 3.3.1 at commit
  `1d7a041554e5c069d8c1e5b68c06b90e45db7af6`.
- The Fortran driver is the upstream build with `FLAGS=-g -O3`.
  The commented `-O0` line is not used. No quick mode exists.
- The spectral arm is the same Python factor as bench-b.

## Records

Each i-PI rung stores the steps used, whether the optimization
converged, ln kappa when it did, wall seconds, exit status,
terminating signal, and RssAnon of the server and the driver.

RssAnon after exec is read in-process: the server writes
`/proc/self/status` before it imports i-PI, and the driver
writes the same field at the first executable statement. The
campaign process also reads `/proc/<pid>/status` until each
process exits and stores the peak beside the startup value.

The driver tally is one integer per force evaluation, written
only when `IPI_FORCE_COUNT` is set. The patch is
`code/si/patches/ipi-driver-tally.patch`. The potential and
the returned forces are unchanged.

Quartiles are Hyndman-Fan type 7.
Note 2026-11-28: the ratio sentence was added after the runs.
The last sample started `2026-11-27T18:03:38+00:00`.
The headline is the post-fix n=3
median ratio, and the pooled n=6 ratio is sensitivity only.
Both are lower bounds (i-PI censored at the wall budget).
The Mann-Whitney test on the two wall samples is the exact
two-sided test.
CORRECTED 2026-11-29: The six-row median ratio is not the headline.

## Bench-b step-cap check

The committed samples in
`data/records/presub11-bench-a-samples.jsonl` contain six
150 K i-PI rows, orders 2, 33, 36, 37, 40 and 41. Each row
has eight rungs, and every rung has `optimization_converged`
false. That is 0 converged rungs out of 48. The bench-b
harness fixes `total_steps` at 20, and the bench-b summary
records `total_steps` 20. This arm asks whether that miss
survives at 200 steps. It does not assume the answer.
