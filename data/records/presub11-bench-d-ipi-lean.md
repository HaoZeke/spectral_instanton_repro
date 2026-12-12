# Presubmission 11 bench-d: memory-lean i-PI config

Arm identifier: `presub11-bench-d-ipi-lean`
Label: `memory-lean i-PI config`

This arm evaluates a fixed, documented memory-lean i-PI 3.3.1 input
configuration at 150 K on the H + CH4 CBE surface. It is never mixed
with or compared as the bench-b ladder. All settings below are fixed
before any timing or preflight run and are not tuned against results.

## Lean i-PI configuration and manual citations

Templates are fixed in
`data/records/presub11-bench-d-ipi-lean-config/initial.xml` and
`data/records/presub11-bench-d-ipi-lean-config/continuation.xml`, with
the machine-readable manifest in `config.json`. Every memory-relevant
option is documented in the i-PI 3.3.1 manual (`docs/src/`) or input
reference (`ipi/inputs/`):

1. `<opt> lanczos </opt>` (changed from `nichols`)
   - Citation: Input Reference, `instanton -> opt`
     (`ipi/inputs/motion/instanton.py`).
   - Manual text: "For small system sizes nichols is recomended. Lanczos
     is tailored for big bigger than nbeads*natoms >~38*64."
   - Reason: At 150 K with `natoms = 6`, the bead ladder climbs through
     `nbeads = 512..4096` (`nbeads * natoms = 3072..24576`, exceeding
     `38 * 64 = 2432`). `nichols` allocates and diagonalizes dense
     `(18 * nbeads)^2` matrices, exhausting host RAM at `nbeads = 2048`.
     `lanczos` switches to banded `(19, 18 * nbeads)` Hessian storage
     and banded Scipy eigensolver and linear solver calls.

2. `<simulation ... safe_stride='20'>` (changed from default `1`)
   - Citation: Troubleshooting, `I-PI is slow! -> reduce the stride of
     internal checkpoints` (`docs/src/troubleshooting.rst`), and Input
     Reference, `simulation -> safe_stride`
     (`ipi/inputs/simulation.py`).
   - Reason: With `safe_stride=1`, i-PI copies full simulation state
     arrays into internal rollback checkpoint buffers on every step.
     Setting `safe_stride='20'` (equal to `total_steps=20`) eliminates
     per-step state cloning across steps 1..19 while preserving
     automatic `RESTART` emission at exit.

3. `<simulation ... threading='False'>` (changed from default `True`)
   - Citation: Input Reference, `simulation -> threading`
     (`ipi/inputs/simulation.py`).
   - Reason: The protocol uses one `<system>`, so multi-system thread
     parallelism provides no benefit while creating a thread pool and
     per-thread state. Disabling it avoids thread-pool allocation.

4. `<simulation mode='static' ...>` (changed from default `md`)
   - Citation: Input Reference, `simulation -> mode`
     (`ipi/inputs/simulation.py`), and `Features -> Instanton rate
     theory` (`docs/src/features.rst`).
   - Reason: Instanton optimization has no MD timestep; `mode='static'`
     declares static optimization explicitly.

5. `<output prefix='{prefix}'/>` (empty `<output>` element; disables
   periodic `<properties>` and `<trajectory>` tags)
   - Citation: `Output files` (`docs/src/output-files.rst`), `Output
     files -> Soft exit and RESTART` (`docs/src/output-files.rst`),
     `Troubleshooting -> I-PI is slow! -> reduce I/O`
     (`docs/src/troubleshooting.rst`), and Input Reference, `output`
     (`ipi/inputs/outputs.py`).
   - Reason: Omitting `<output>` triggers `InputOutputs.make_default()`,
     which enables default property, trajectory, and checkpoint files.
     Providing an empty `<output prefix='{prefix}'/>` disables all
     periodic output files and buffers while retaining automatic
     `RESTART` checkpoint creation at exit.

6. `<alt_out> -1 </alt_out>` (changed from `10`)
   - Citation: Input Reference, `instanton -> alt_out`
     (`ipi/inputs/motion/instanton.py`).
   - Manual text: "-1 will suppress the output (except the last one)."
   - Reason: Suppresses intermediate instanton geometry, potential, and
     `(18, 18 * nbeads)` Hessian dumps while keeping final converged
     output.

7. `<simulation ... verbosity='low' ...>` (kept from bench-b)
   - Citation: Input Reference, `simulation -> verbosity`
     (`ipi/inputs/simulation.py`).
   - Reason: Avoids `debug` `tracemalloc` overhead and `medium`/`high`
     per-step stdout logs while retaining the `verbosity.low` final
     Hessian marker.

## Differences from bench-b and unchanged settings

Bench-d keeps the physical model, step and convergence parameters, and
ladder protocol from bench-b, while changing the instanton eigensolver
and runtime/output options as listed in items 1-6 above.

What differs from bench-b:
- Optimizer eigensolver and linear solver: `<opt> lanczos </opt>`
  (banded `(19, 18 * nbeads)` Hessian storage and banded Lanczos
  solver) instead of `<opt> nichols </opt>` (dense `(18 * nbeads)^2`
  Hessian storage and diagonalization).
- Internal rollback checkpoint stride: `safe_stride='20'` instead of the
  default `1`.
- Multi-system threading: `threading='False'` instead of the default
  `True`.
- Simulation mode: `mode='static'` instead of the default `md`.
- Periodic output: empty `<output prefix='{prefix}'/>` instead of
  `<properties stride='1' filename='out'> [ step, potential ]
  </properties>`.
- Intermediate instanton output: `<alt_out> -1 </alt_out>` instead of
  `<alt_out> 10 </alt_out>`.

What remains unchanged from bench-b:
- Surface and driver: CBE H + CH4 (`ch4hcbe`), analytic NDER=1
  gradient, central-difference Hessian (`1e-5` bohr step).
- Temperature and ensemble: `150.0` K (`<temperature units='kelvin'>`),
  no thermostat, no timestep.
- Step, tolerance, and Hessian-update parameters:
  `<total_steps> 20 </total_steps>`, `<tolerances>` energy `5e-6`,
  force `5e-6`, position `1e-3`, `<delta> 0.1 </delta>`,
  `<biggest_step> 0.3 </biggest_step>`,
  `<hessian_update> powell </hessian_update>`,
  `<hessian_asr> poly </hessian_asr>`,
  `<hessian_final> True </hessian_final>`, and `verbosity='low'`.
- Initial geometry and continuation: `cbe_saddle.npz` for `ts.xyz` and
  `hessian.dat`; `interpolate_instanton` from the prior converged
  `RESTART` when a rung converges.
- Bead ladder and stop rule: `factor` from `16` to `2048` doubling by
  `2` (`half_beads = factor * 300 / temperature`, i.e. `32` to `4096`,
  `full_beads = 2 * half_beads`), `1,000,000` total force-call cap,
  stopping at the first rung within `1e-4` in `ln kappa` of its `p2`
  (`a + b / N^2`) or `p4` (`a + b / N^2 + c / N^4`) intercept.

## Protocol rules

- Sample size and interleaving: `n >= 6` i-PI 150 K runs, each
  interleaved in ABBA cycle order with a spectral 150 K anchor run
  (cycle 1: spectral, i-PI; cycle 2: i-PI, spectral; alternating).
- Core and thread pinning: all runs pinned to the same single CPU core
  via `taskset -c` and `os.sched_setaffinity`, with `OMP_NUM_THREADS=1`,
  `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, and
  `NUMEXPR_NUM_THREADS=1`.
- Success criteria: converged `ln kappa` within `1e-4` of
  `11.450226187272166`, and also reported against the independent
  150 K H + CH4 bead interval `[11.4502260, 11.4502262]`.
- Per-rung telemetry: each rung captures process exit status,
  terminating signal, peak `RssAnon` and `VmHWM` for both the i-PI
  server and `driver.x` sampled from `/proc/<pid>/status` at `<= 1 s`
  intervals (with a `<= 0.5 s` target period), `dmesg` / cgroup OOM
  lines when readable, and rung wall time.
- Refusal policy: any rung that still runs out of memory is recorded as
  a refusal and kept in the dataset; it is never dropped, retuned, or
  retried.

## VM memory note

Preflight values recorded on the execution host before timing:
- Machine identity hash:
  `56d69cc676eddd7b5b19edcf8be8f9a8b104443dfc011978aedd0aab98a6e4da`
- `MemTotal`: `47.06 GiB` (`49342816 kB`)
- Cgroup `memory.max`: `46.06 GiB` (`49453301760` bytes)
- Swap: `0` (`SwapTotal: 0 kB`)
- `nproc`: `8`

Re-read directly from `/proc/meminfo`, the workload cgroup
`memory.max`, and `os.cpu_count()` on the VM running this campaign;
these values describe this VM's own memory envelope.
