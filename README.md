# Spectral instanton benchmarks

This is the numerical companion to *Dealiased and chirped cosine instantons with a Hill determinant for ring-polymer tunneling factors* by Rohit Goswami. It includes a Snakemake workflow, an analytic example, measurement records and checks on the molecular calculations.

## Start with an analytic barrier

Use [Pixi](https://pixi.sh/) on x86-64 Linux. The lockfile fixes Python, Snakemake, the numerical libraries and the Fortran compiler. Work from the directory containing the Snakefile.

```console
pixi run --locked smoke
cat results/checks/eckart.json
```

The example solves for a periodic orbit on the symmetric Eckart barrier at twice the crossover inverse temperature. It computes a sequence of fluctuation determinants and a separate bead sequence. The analytic value of log κ is 8.1613918581. The first sampled cosine count and Hill cutoff to meet an error target of 10⁻⁷ in separate scans are 20 and 24. The joint calculation in `results/csv/eckart-joint.csv` shows why using both at once misses the target.

## Reproduce the article

Use the [workflow](https://github.com/HaoZeke/spectral_instanton_repro) and the [benchmark dataset](https://huggingface.co/datasets/rgoswami/spectral-instanton-repro) at `v1.0.0`. The numerical archive is identified by [10.5281/zenodo.25122920](https://doi.org/10.5281/zenodo.25122920). From the unpacked archive, first verify all supplied files, then regenerate the numerical outputs.

```console
sha256sum --quiet -c SHA256SUMS
pixi run --locked software
pixi run --locked full
```

For a Git checkout, fetch the inputs instead. The workflow verifies each of the 449 files against `config/records.sha256`. Access to a restricted dataset requires a Hugging Face login with read permission.

```console
git clone --branch v1.0.0 https://github.com/HaoZeke/spectral_instanton_repro.git
cd spectral_instanton_repro
pixi run --locked fetch
pixi run --locked full
```

`full` evaluates the Eckart example at 156 pairs of cutoffs, compiles the bundled CBE surface, computes the methane checks and fits both hydrogen exchange models. It parses the stored benchmark records and regenerates the publication figures, numerical tables and values. It writes into `results/`. Figures use vector graphics wherever possible. The borane figures and saddle image come directly from the independent electronic-structure benchmark.

| Output | How to read it |
| --- | --- |
| `checks/eckart.json` and `checks/joint.json` | Absolute errors refer to the analytic semiclassical log factor. |
| `checks/records.json` | The signed determinant and saddle normalization are reconstructed from the even and odd sectors. The reported intervals assume continued contraction of the successive grid differences. |
| `checks/response.json` | Separate diagnostics for the gradient convention, signed half-period response, local integrals, repetitions of the orbit and a finite energy window. |
| `csv/cbe-rate-ratios.csv` | Rates divided by the corresponding quantum dynamics value on the same surface. Agreement of two instanton discretizations tests a different question. |
| `csv/coupled-beta.csv` | Comparison at nominal temperature and at equal inverse temperature. The two Boltzmann constants differ by about 1.15 parts per million. |
| `csv/h3-sensitivity.csv` | Sensitivity of the relaxed-path WKB calculation to the energy grid and to the Gaussian process fit. Two-dimensional instantons are reported separately. |
| `tables/`, `csv/` and `figures/` | Table bodies, numerical series and figures. The root of `results/` also contains the numerical macros read by the article. |

The full run uses stored wall times, electronic energies, fitted-path data and sampling diagnostics. Times belong to their stated hardware and solver version. The dataset includes the measured diffusion Monte Carlo energies, errors and blocking checks, along with the inputs to the conditional fits. It does not contain stochastic trajectories, every electronic-structure checkpoint or the six soft-doublet training arrays. The statistical comparisons use the data actually supplied.

## Recompute selected measurements

The [solver](https://github.com/HaoZeke/spectral-instanton) is distributed independently. Place a checkout with all release tags beside this repository as `../spectral-instanton` or set `SPECTRAL_GIT` to its path. `pixi run --locked software` uses the tags and `config/software.sha256` to produce the numerical source trees. The archive already includes them. All the source releases are selected in `config/software.json`.

The compiled calculations require Rust with Cargo, a C compiler, CMake, BLAS and LAPACK. Install the Rust toolchain named in each crate. Keep network access for the first Cargo build or use a populated Cargo cache. The drivers use the Cargo lockfiles. The Fortran surface is built from source.

| Command | Calculation |
| --- | --- |
| `pixi run --locked compiled` | Repeat the eight methane switch configurations on one core, and the coupled-well comparisons at 100 and 150 K. |
| `pixi run --locked rings` | Build the independent ring solver at `v0.7.0` and run three convergence studies up to 16,384 beads at 100, 150 and 300 K. |
| `pixi run --locked snakemake --cores 2 hydrogen_grid` | Recompute the collinear electronic grid with PySCF 2.15.1, recording convergence retries, spin and the fixed asymptotic entries. This requires access to the Python wheels. |
| `pixi run --locked snakemake --cores 1 presub11_bench_d_ipi_lean` | Repeat the six-cycle timing protocol. Set `IPI` to a local i-PI 3.3.1 checkout and `BENCH_CORE` to an allocated core. |

Recomputed solver measurements go into `results/fresh/`. The hydrogen grid and timing scratch data go into `build/`. The measured inputs under `records/` and `measurements/` stay unchanged. For explicit control over resources, run `pixi run --locked snakemake --profile profiles/local full`. The Terra and Elja profiles specify resources inside a scheduler allocation. They do not request the allocation.

## Checks and deposit

`pixi run --locked test` runs the numerical regression suite. It additionally requires Sollya on PATH and the Stark–Werner F + H₂ surface. Supply the original `sw.f` and `prepot.f` under `build/pes/` or let the rule try the University of Oklahoma source. The workflow checks both SHA-256 values against `workflow/stark_werner.py`. These external sources are used only by the regression suite. The calculations in `full` require neither file.

`pixi run --locked snakemake --cores 2 test_deposit` checks the archive validator. `pixi run --locked archive` assembles the checked workflow, numerical outputs, records and tagged sources under `dist/`, reads back every member and writes a detached SHA-256 checksum. The archive excludes binary libraries, TeX, submission files and correspondence. The workflow regenerates the numerical TeX fragments.

See `CITATION.cff` for citation metadata and `LICENSE` for the workflow license. The solver sources and the third-party potential retain their own license notices.
