# Spectral instanton benchmarks

This is the numerical companion to *Dealiased and chirped cosine instantons with a Hill determinant for ring-polymer tunneling factors* by Rohit Goswami. It includes a Snakemake workflow, an analytic example, measurement records and checks on the molecular calculations.

## Start with an analytic barrier

Use [Pixi](https://pixi.sh/) 0.86 or newer on x86-64 Linux. The lockfile fixes Python, Snakemake, the numerical libraries and the Fortran compiler. Work from the directory containing the Snakefile.

```console
pixi run --locked snakemake --cores 1 --forceall smoke
cat results/checks/eckart.json
```

The example solves for a periodic orbit on the symmetric Eckart barrier at twice the crossover inverse temperature. It computes a sequence of fluctuation determinants and a separate bead sequence. The analytic value of log κ is 8.1613918581. The first sampled cosine count and Hill cutoff to meet an error target of 10⁻⁷ in separate scans are 20 and 24. The joint calculation in `results/csv/eckart-joint.csv` shows why using both at once misses the target.

## Reproduce the article

Use the [workflow](https://github.com/HaoZeke/spectral_instanton_repro) and the [benchmark dataset](https://huggingface.co/datasets/rgoswami/spectral-instanton-repro) at `v1.0.2`. The numerical archive is identified by [10.5281/zenodo.25122920](https://doi.org/10.5281/zenodo.25122920). From the unpacked archive, first verify all supplied files, then regenerate the numerical outputs.

```console
sha256sum --quiet -c SHA256SUMS
pixi run --locked software
pixi run --locked snakemake --cores 2 --forceall full
```

The archive includes an Eckart scan computed on an AMD EPYC processor. `--forceall` regenerates both the separate scans and the two-dimensional grid on your processor. This keeps roundoff differences between linear algebra kernels out of the comparison at shared grid points. The checksums refer to the supplied files, so verify them before regenerating outputs.

For a Git checkout, fetch the inputs instead. The workflow verifies each of the 458 files against `config/records.sha256`. Access to a restricted dataset requires a Hugging Face login with read permission.

```console
git clone --branch v1.0.2 https://github.com/HaoZeke/spectral_instanton_repro.git
cd spectral_instanton_repro
pixi run --locked fetch
pixi run --locked full
```

`full` evaluates the Eckart example at 156 pairs of cutoffs, compiles the bundled CBE surface, computes the methane checks and fits both hydrogen exchange models. It parses the stored benchmark records and regenerates the publication figures, numerical tables and values. It writes into `results/`. Figures use vector graphics wherever possible. The borane rate and cost figures combine the independent starts with all twenty native continuation levels. The original benchmark figures and saddle image are preserved in `records/inputs/borane/`. Its `paths/` directory contains the optimized reactant and saddle, the ten-image line-integral path and its 240-bead reconstruction at 208.918 K, and the 128 saved configurations of the i-PI half-ring at 200 K. The dataset card lists the source and path for each file.

| Output | How to read it |
| --- | --- |
| `checks/eckart.json` and `checks/joint.json` | Absolute errors refer to the analytic semiclassical log factor. |
| `checks/records.json` | The signed determinant and saddle normalization are reconstructed from the even and odd sectors. The reported intervals assume continued contraction of the successive grid differences. |
| `checks/eckart-modes.json` | Low modes of the fluctuation operator, checked by Fourier refinement and an independent finite-difference calculation. |
| `checks/precision.json` and `csv/cbe-ring-sensitivity.csv` | Solver error and the response of the bead extrapolation to a change in seed or stopping threshold. |
| `checks/action.txt` and `checks/gamma2.txt` | Interval calculations at 50 decimal digits and independent high-precision reference calculations. |
| `checks/response.json` | Separate diagnostics for the gradient convention, signed half-period response, local integrals, repetitions of the orbit and a finite energy window. |
| `csv/cbe-rate-ratios.csv` | Rates divided by the corresponding quantum dynamics value on the same surface. Agreement of two instanton discretizations tests a different question. |
| `csv/borane-comparison.csv` and `csv/borane-effort.csv` | Rate differences use the 64-bead i-PI reference at the same temperature. The effort summary includes both returned rates and unsuccessful attempts. |
| `csv/coupled-beta.csv` | Comparison at nominal temperature and at equal inverse temperature. The two Boltzmann constants differ by about 1.15 parts per million. |
| `figures/fig-molecular-paths.pdf` and `figures/fig-borane-paths.pdf` | Molecular positions on the cosine orbits and the two ammonia borane paths. The view and scale are fixed for each system. |
| `csv/molecular-contacts.csv` | Unprojected interatomic distances in ångströms. Atom and frame indices begin at zero in the stored order. Only the two cosine expansions have a phase column. The LI images, interpolated ring and i-PI half-ring have different sampling conventions. |
| `csv/h3-sensitivity.csv` | Sensitivity of the relaxed-path WKB calculation to the energy grid and to the Gaussian process fit. Two-dimensional instantons are reported separately. |
| `tables/`, `csv/` and `figures/` | Table bodies, numerical series and figures. The root of `results/` also contains the numerical macros read by the article. |

The full run uses stored wall times, electronic energies, fitted-path data and sampling diagnostics. Times belong to their stated hardware and solver version. The dataset includes the measured diffusion Monte Carlo energies, errors and blocking checks, along with the inputs to the conditional fits. It does not contain stochastic trajectories, every electronic-structure checkpoint or the six soft-doublet training arrays. The statistical comparisons use the data actually supplied.

## Recompute selected measurements

The [solver](https://github.com/HaoZeke/spectral-instanton) is distributed independently. Place a checkout with all release tags beside this repository as `../spectral-instanton` or set `SPECTRAL_GIT` to its path. `pixi run --locked software` uses the tags and `config/software.sha256` to produce the numerical source trees. The archive already includes them. All the source releases are selected in `config/software.json`.

The compiled calculations use Cargo with the Rust 1.89.0 toolchain specified in the crates. With rustup, run `rustup toolchain install 1.89.0 --profile minimal`. The optional compiler comparison also requires 1.100.1. The Pixi environment supplies C, Fortran, CMake, BLAS and LAPACK. Keep network access for the first Cargo build or use a populated Cargo cache. The drivers use locked dependencies and compile the Fortran potential from source.

| Command | Calculation |
| --- | --- |
| `pixi run --locked compiled` | Repeat eight methane cases at `jcp-2026.1`, twelve at `jcp-2026.2`, and the four coupled-well calculations at `v0.11.0`. |
| `pixi run --locked snakemake --cores 8 carry_solver` | Recompute ten combinations of four derivative options at 100, 150, 200 and 300 K with `jcp-2026.3`, three times each. |
| `pixi run --locked compiler-check` | Compare the matched and nominal inverse-temperature calculations using Rust 1.89.0 and 1.100.1. |
| `pixi run --locked proofs` | Build the Lean library and check the axioms of all 107 named theorems and lemmas. |
| `pixi run --locked rings` | Build the independent ring solver at `v0.7.0` and run three convergence studies up to 16,384 beads at 100, 150 and 300 K. |
| `pixi run --locked snakemake --cores 2 hydrogen_grid` | Recompute the collinear electronic grid with PySCF 2.15.1, recording convergence retries, spin and the fixed asymptotic entries. This requires access to the Python wheels. |
| `pixi run --locked snakemake --cores 1 presub11_bench_d_ipi_lean` | Repeat the six-cycle timing protocol. Set `IPI` to a local i-PI 3.3.1 checkout and `BENCH_CORE` to an allocated core. |

At 150 K, the measured combination of curvature interpolation, continuation prediction, secant updates and chord Hessian reuse takes 8,280 forces and 6,421 Hessian-vector products. Counting a product as two gradients gives 21,122 gradient equivalents. The three i-PI rings use 23,008 gradients. The record in `records/benchmarks/elja/call_carry_profile.txt` used Rust 1.95.0 on one Xeon Gold 6248R core. Use `RUSTUP_TOOLCHAIN=1.95.0` with the `carry_solver` command for this compiler. The recorded times and counts are kept separate from fresh results. The reference checks at 150 and 300 K use the extrapolated bead intervals.

Recomputed solver measurements go into `results/fresh/`. The hydrogen grid and timing scratch data go into `build/`. The measured inputs under `records/` and `measurements/` stay unchanged. For explicit control over resources, run `pixi run --locked snakemake --profile profiles/local --forceall full`. The Terra and Elja profiles specify resources inside a scheduler allocation. They do not request the allocation.

## Formal and numerical checks

The proof target needs Lean and Lake at the version in `lean/lean-toolchain` (4.35.0) and network access to the locked Mathlib dependencies and their compiled cache. It writes the declaration list and dependencies to `results/fresh/proofs.json`. Compare this file with `measurements/proofs.json` for the release. On older Linux systems where the bundled Clang needs a newer C library, set `LEAN_CC` and `LEAN_AR` to the absolute paths of `x86_64-conda-linux-gnu-gcc` and `x86_64-conda-linux-gnu-ar` in the Pixi environment's `bin/` directory and include the Lean installation's `lib/` in `LIBRARY_PATH`.

The proofs cover scalar inequalities and identities. The sampled intervals test implementations at specified points. Neither establishes an error bound for a molecular rate. The malonaldehyde section of `results/checks/records.json` separates agreement on the search grid from the independently normalized rate.

## Tests and deposit

`pixi run --locked test` runs the numerical regression suite. It additionally requires Sollya on PATH and the Stark–Werner F + H₂ surface. Supply the original `sw.f` and `prepot.f` under `build/pes/` or let the rule try the University of Oklahoma source. The workflow checks both SHA-256 values against `workflow/stark_werner.py`. These external sources are used only by the regression suite. The calculations in `full` require neither file.

`pixi run --locked snakemake --cores 2 test_deposit` checks the archive validator. `pixi run --locked archive` assembles the checked workflow, numerical outputs, records and tagged sources under `dist/`, reads back every member and writes a detached SHA-256 checksum. The archive excludes binary libraries, TeX, submission files and correspondence. The workflow regenerates the numerical TeX fragments.

See `CITATION.cff` for citation metadata and `LICENSE` for the workflow license. The solver sources and the third-party potential retain their own license notices.
