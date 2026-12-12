# Presubmission 11 bench-b recut

The benchmark series is based on develop commit `3060c2ce`. The five existing
bench commits were replayed in their original order without conflicts. Rows
033 through 042 were not rerun because their persisted result and component
logs survived.

## Reference interpretation

The 150 K protocol reference `11.450226187272166` is spectral-instanton's own
value. Therefore, a 150 K i-PI miss against it is a code-vs-code disagreement.
It is not an independent validation result.
CORRECTED 2026-11-29: the paragraph above stays as first written. The figure 11.450226187272166 is a judge reference: it is spectral-instanton's own value, not an independent referee value, so a 150 K i-PI miss against it is a code-vs-code disagreement, not an independent validation result.

The independent 150 K H + CH4 bead interval is `[11.4502260, 11.4502262]`.
The literal arm checks are:

| Temperature | Arm | Median ln kappa | Interval result | Distance |
|---:|---|---:|---|---:|
| 150 K | spectral | 11.450278905405037 | outside above | 5.2705405037656305e-5 |
| 150 K | i-PI | unavailable | not evaluable | unavailable |
| 300 K | spectral | 2.2733909676899233 | outside below | 9.176835032310077 |
| 300 K | i-PI | 2.273703266565206 | outside below | 9.176522733434794 |

The 150 K spectral ln kappa 11.450279 is 5.27e-5 above the interval's
upper end 11.4502262. That difference is already in ln kappa units (relative
about 4.6e-6), so it is inside the 1e-4 ln kappa bar against the independent
interval too. It remains literally outside the interval.

The 300 K entries are literal cross-temperature comparisons with a 150 K
interval and are not correctness tests. The 150 K i-PI arm produced no
converged ln kappa, so an inside/outside classification or numeric distance
would be invented and is intentionally not reported.

## Protocol results

| Temperature | Arm | n | Median ln kappa | Median wall s | Meets | Misses |
|---:|---|---:|---:|---:|---:|---:|
| 150 K | spectral | 6 | 11.450278905405037 | 1.8381111444973612 | 6 | 0 |
| 150 K | i-PI | 6 | unavailable | 27608.689713129497 | 0 | 6 |
| 300 K | spectral | 8 | 2.2733909676899233 | 0.524224137996498 | 8 | 0 |
| 300 K | i-PI | 8 | 2.273703266565206 | 1247.203682402498 | 0 | 8 |

At 150 K, i-PI did not reach a converged ln kappa within this VM's
memory. The i-PI-over-spectral median wall-time ratio of
`15020.14162515684` is a lower bound only, not a convergence-speed result.
The 300 K ratio is `2379.142034872934`.

Pair 1 used core 7. Rows 033 through 042 used core 0. Every recorded thread
limit was one.

## 150 K memory failures

Rows 033, 036, 037, 040, and 041 all show the same failure. At factors 1024
and 2048, the i-PI server was killed by the kernel OOM killer and the driver
reported that the server quit or the connection broke. The short rung times
of roughly 95 to 200 seconds are failed memory allocations, not fast
converged calculations. Every row remains included with null ln kappa.

MemTotal was recorded as 49342816 kB. The run-time cgroup `memory.max` and
peak RssAnon were not recorded. The r3 audit observed `memory.max` as
49453301760 bytes, but does not relabel that later observation as a run-time
measurement. The table reports the kernel anon-rss value at kill separately.

| Row | Factor | Half beads | Wall s | MemTotal kB | Run `memory.max` | Audit `memory.max` bytes | Peak RssAnon kB | Kernel anon-rss at kill kB |
|---:|---:|---:|---:|---:|---|---:|---|---:|
| 033 | 1024 | 2048 | 94.95409443699464 | 49342816 | not recorded | 49453301760 | not recorded | 48006788 |
| 033 | 2048 | 4096 | 204.01327324600425 | 49342816 | not recorded | 49453301760 | not recorded | 47944152 |
| 036 | 1024 | 2048 | 106.51874452200718 | 49342816 | not recorded | 49453301760 | not recorded | 47998784 |
| 036 | 2048 | 4096 | 194.10101191699505 | 49342816 | not recorded | 49453301760 | not recorded | 47945172 |
| 037 | 1024 | 2048 | 132.12007588599226 | 49342816 | not recorded | 49453301760 | not recorded | 47996972 |
| 037 | 2048 | 4096 | 196.62480469499133 | 49342816 | not recorded | 49453301760 | not recorded | 47933640 |
| 040 | 1024 | 2048 | 95.00653569900896 | 49342816 | not recorded | 49453301760 | not recorded | 47996684 |
| 040 | 2048 | 4096 | 201.2013080729812 | 49342816 | not recorded | 49453301760 | not recorded | 47932968 |
| 041 | 1024 | 2048 | 96.09177216998069 | 49342816 | not recorded | 49453301760 | not recorded | 47994288 |
| 041 | 2048 | 4096 | 198.1771024769987 | 49342816 | not recorded | 49453301760 | not recorded | 47931280 |

The raw kernel excerpt in the committed logs contains kill evidence for all
ten rungs and contains no host paths. Each row's structured evidence cites
the matching rung driver log.
The final kernel OOM timestamp is later than the recorded ended_at by
90 s for row 033, 90 s for row 036, 1 s for row 037,
0 s for row 040, and 0 s for row 041; the cause is not established,
with dmesg -T clock skew the likely but unverified explanation.

## Exit status

The runner captured outer-process exit status 0 for rows 033 through 042 before
appending each row. Earlier rows did not persist a captured process status and
are marked `unrecorded`. No status was inferred from scientific convergence.
