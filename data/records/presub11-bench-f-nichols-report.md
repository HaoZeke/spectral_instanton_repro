# Bench-f nichols results

Arm: presub11-bench-f-nichols. Temperature 150 K.
total_steps 200. Wall budget 36000 s.
Judge reference 11.450226187272166 with bar 0.0001.
It is not an independent referee value.
Note 2026-11-28: the sentence that this is not an independent referee
value was added after the runs. The last sample started
2026-11-27T18:03:38+00:00. It changes no threshold.
An i-PI extrapolation is a miss while its own bar is open.

Headline, post-fix only, n=3 per arm.
Spectral median wall 87.08725511599914.
i-PI censored median wall 36004.66326327599.
Ratio 413.43205978094295 is a
lower bound (i-PI censored at the wall budget).
Exact two-sided p 0.1.

Sensitivity, pooled n=6 per arm.
Rows 1, 2, 3, 4, 5, 6 predate the harness/judge fix.
Walls are perf_counter time,
and on rows 2, 3, 6 the calendar spans are
row 2 118429.0 s, row 3 127863.0 s, row 6 97298.0 s
against wall_s of about 36005 s,
and the rung sums are 2151.650938012004-2314.527617083004 s under
wall_s.
Spectral walls, type 7:
{'n': 6, 'median': 87.21285885749967, 'q1_type7': 86.3292827952464,
'q3_type7': 87.4274042364923, 'iqr': 1.098121441245894}
meets 6 misses 0.
Spectral ln kappa, type 7:
{'n': 6, 'median': 11.450226198838124, 'q1_type7': 11.450226198838124,
'q3_type7': 11.450226198838124, 'iqr': 0.0}

i-PI walls, type 7:
{'n': 6, 'median': 36004.80589623399, 'q1_type7': 36004.397188059746,
'q3_type7': 36005.192841863, 'iqr': 0.7956538032522076}
meets 0 misses 6.
i-PI ln kappa:
unclassified because the ladder is open.

i-PI over spectral median wall ratio:
412.8382714189382
lower bound (i-PI censored at the wall budget).
censored i-PI runs: 6.
Exact Mann-Whitney U, spectral then i-PI:
U 0
two-sided p 0.0021645021645021645

Bench-b 150 K i-PI check from the committed samples:
runs 6, rungs 48, converged 0.
Orders: [2, 33, 36, 37, 40, 41].

Independent bead interval check on the i-PI median:
unclassified because the ladder is open.
An inside/outside classification is not reported.

Note 2026-11-26: run-007-stopped is an operator-renamed tree. The runner
does not create that name. Its ipi.out hashes match no scored run, and
it has no sample row, so it is not scored. The scored run-007 started
2026-11-26T11:55:45+00:00 and is the only deposited row for that index.
A wall_budget or oom stop keeps its row and is not retried. The
deposited records do not order this tree against that start, so they do
not show whether it is an earlier operator stop or a later retry. Either
way it is unscored and is outside the n=3 median.

Per run
run 1 cycle 1 spectral
wall 114.4974834950001 ln 11.450226198838124
label pre-fix
verdict meets stop unavailable

run 2 cycle 1 ipi
wall 36004.184049264004 ln 11.450373624996415
label pre-fix
Walls are perf_counter time,
and on rows 2, 3, 6 the calendar spans are
row 2 118429.0 s, row 3 127863.0 s, row 6 97298.0 s
against wall_s of about 36005 s,
and the rung sums are 2151.650938012004-2314.527617083004 s under
wall_s.
verdict misses stop wall_budget
factor 16 steps 24 conv true
ln 12.154650371948625 wall 15.55692301299996
server rss after 4968 peak 85984
driver rss after 196 peak 376
exit 0/0 sig unavailable/unavailable oom 0 stop unavailable
factor 32 steps 5 conv true
ln 11.630145917366367 wall 21.474401349000118
server rss after 4964 peak 181044
driver rss after 192 peak 372
exit 0/0 sig unavailable/unavailable oom 0 stop unavailable
factor 64 steps 5 conv true
ln 11.495561478061747 wall 152.7678673339999
server rss after 4968 peak 430064
driver rss after 196 peak 376
exit 0/0 sig unavailable/unavailable oom 0 stop unavailable
factor 128 steps 5 conv true
ln 11.461680684224918 wall 2122.686122143
server rss after 4968 peak 1627548
driver rss after 192 peak 368
exit 0/0 sig unavailable/unavailable oom 0 stop unavailable
factor 256 steps 5 conv true
ln 11.453194111901432 wall 18331.150765445
server rss after 4972 peak 6248296
driver rss after 196 peak 376
exit 0/0 sig unavailable/unavailable oom 0 stop unavailable
factor 512 steps 1 conv false
ln unavailable wall 13046.020352896998
server rss after 4968 peak 13618976
driver rss after 192 peak 372
exit 0/unavailable sig unavailable/15 oom 0 stop wall_budget

run 3 cycle 2 ipi
wall 36005.27427942 ln 11.450373624996415
label pre-fix
verdict misses stop wall_budget
factor 16 steps 24 conv true
ln 12.154650371948625 wall 12.380941477997112
server rss after 4968 peak 85976
driver rss after 196 peak 376
exit 0/0 sig unavailable/unavailable oom 0 stop unavailable
factor 32 steps 5 conv true
ln 11.630145917366367 wall 18.342521612001292
server rss after 4972 peak 180964
driver rss after 196 peak 372
exit 0/0 sig unavailable/unavailable oom 0 stop unavailable
factor 64 steps 5 conv true
ln 11.495561478061747 wall 119.73433422499511
server rss after 4968 peak 447416
driver rss after 196 peak 372
exit 0/0 sig unavailable/unavailable oom 0 stop unavailable
factor 128 steps 5 conv true
ln 11.461680684224918 wall 1005.3495847160011
server rss after 4968 peak 1631836
driver rss after 192 peak 372
exit 0/0 sig unavailable/unavailable oom 0 stop unavailable
factor 256 steps 5 conv true
ln 11.453194111901432 wall 15646.697744719997
server rss after 4968 peak 6248300
driver rss after 196 peak 372
exit 0/0 sig unavailable/unavailable oom 0 stop unavailable
factor 512 steps 1 conv false
ln unavailable wall 17051.118214657006
server rss after 4968 peak 16277952
driver rss after 192 peak 372
exit 0/unavailable sig unavailable/15 oom 0 stop wall_budget

run 4 cycle 2 spectral
wall 87.3384625990002 ln 11.450226198838124
label pre-fix
verdict meets stop unavailable

run 5 cycle 3 spectral
wall 85.58472356200218 ln 11.450226198838124
label pre-fix
verdict meets stop unavailable

run 6 cycle 3 ipi
wall 36004.948529192 ln 11.450373624996415
label pre-fix
verdict misses stop wall_budget
factor 16 steps 24 conv true
ln 12.154650371948625 wall 12.27202357299393
server rss after 4968 peak 85984
driver rss after 192 peak 368
exit 0/0 sig unavailable/unavailable oom 0 stop unavailable
factor 32 steps 5 conv true
ln 11.630145917366367 wall 17.33356461999938
server rss after 4968 peak 180944
driver rss after 192 peak 368
exit 0/0 sig unavailable/unavailable oom 0 stop unavailable
factor 64 steps 5 conv true
ln 11.495561478061747 wall 121.82526313798735
server rss after 4964 peak 456832
driver rss after 192 peak 368
exit 0/0 sig unavailable/unavailable oom 0 stop unavailable
factor 128 steps 5 conv true
ln 11.461680684224918 wall 979.1834695160069
server rss after 4968 peak 1629152
driver rss after 192 peak 368
exit 0/0 sig unavailable/unavailable oom 0 stop unavailable
factor 256 steps 5 conv true
ln 11.453194111901432 wall 15104.13104259099
server rss after 4968 peak 6248424
driver rss after 196 peak 376
exit 0/0 sig unavailable/unavailable oom 0 stop unavailable
factor 512 steps 1 conv false
ln unavailable wall 17515.755421273003
server rss after 4968 peak 19093992
driver rss after 192 peak 368
exit 0/unavailable sig unavailable/15 oom 0 stop wall_budget

run 7 cycle 4 ipi
wall 36004.66326327599 ln 11.450373624996415
verdict misses stop wall_budget
factor 16 steps 24 conv true
ln 12.154650371948625 wall 11.274209990020609
server rss after 4968 peak 86048
driver rss after 196 peak 372
exit 0/0 sig unavailable/unavailable oom 0 stop unavailable
factor 32 steps 5 conv true
ln 11.630145917366367 wall 17.336533410998527
server rss after 4968 peak 181012
driver rss after 192 peak 368
exit 0/0 sig unavailable/unavailable oom 0 stop unavailable
factor 64 steps 5 conv true
ln 11.495561478061747 wall 118.68716067200876
server rss after 4972 peak 456784
driver rss after 196 peak 376
exit 0/0 sig unavailable/unavailable oom 0 stop unavailable
factor 128 steps 5 conv true
ln 11.461680684224918 wall 953.175283190998
server rss after 4972 peak 1631844
driver rss after 192 peak 368
exit 0/0 sig unavailable/unavailable oom 0 stop unavailable
factor 256 steps 5 conv true
ln 11.453194111901432 wall 13301.453543157986
server rss after 4968 peak 6248416
driver rss after 196 peak 380
exit 0/0 sig unavailable/unavailable oom 0 stop unavailable
factor 512 steps 1 conv false
ln unavailable wall 19558.087981758
server rss after 4968 peak 21569104
driver rss after 192 peak 368
exit 0/unavailable sig unavailable/15 oom 0 stop wall_budget

run 8 cycle 4 spectral
wall 87.08725511599914 ln 11.450226198838124
verdict meets stop unavailable

run 9 cycle 5 spectral
wall 86.07662535499549 ln 11.450226198838124
verdict meets stop unavailable

run 10 cycle 5 ipi
wall 36006.43681185797 ln 11.450373624996415
verdict misses stop wall_budget
factor 16 steps 24 conv true
ln 12.154650371948625 wall 12.277817759022582
server rss after 4968 peak 85940
driver rss after 188 peak 368
exit 0/0 sig unavailable/unavailable oom 0 stop unavailable
factor 32 steps 5 conv true
ln 11.630145917366367 wall 17.33294610399753
server rss after 4968 peak 181080
driver rss after 192 peak 368
exit 0/0 sig unavailable/unavailable oom 0 stop unavailable
factor 64 steps 5 conv true
ln 11.495561478061747 wall 121.45904161100043
server rss after 4968 peak 460544
driver rss after 192 peak 368
exit 0/0 sig unavailable/unavailable oom 0 stop unavailable
factor 128 steps 5 conv true
ln 11.461680684224918 wall 964.1901410769788
server rss after 4964 peak 1631384
driver rss after 192 peak 368
exit 0/0 sig unavailable/unavailable oom 0 stop unavailable
factor 256 steps 5 conv true
ln 11.453194111901432 wall 13704.798822393
server rss after 4964 peak 6248052
driver rss after 196 peak 376
exit 0/0 sig unavailable/unavailable oom 0 stop unavailable
factor 512 steps 1 conv false
ln unavailable wall 19156.639586987993
server rss after 4968 peak 21562964
driver rss after 192 peak 368
exit 0/unavailable sig unavailable/15 oom 0 stop wall_budget

run 11 cycle 6 ipi
wall 36004.308496321 ln 11.450373624996415
verdict misses stop wall_budget
factor 16 steps 24 conv true
ln 12.154650371948625 wall 12.377643935004016
server rss after 4968 peak 86008
driver rss after 192 peak 372
exit 0/0 sig unavailable/unavailable oom 0 stop unavailable
factor 32 steps 5 conv true
ln 11.630145917366367 wall 17.344518485013396
server rss after 4968 peak 180740
driver rss after 196 peak 376
exit 0/0 sig unavailable/unavailable oom 0 stop unavailable
factor 64 steps 5 conv true
ln 11.495561478061747 wall 120.65516257600393
server rss after 4968 peak 434052
driver rss after 192 peak 368
exit 0/0 sig unavailable/unavailable oom 0 stop unavailable
factor 128 steps 5 conv true
ln 11.461680684224918 wall 979.248524538998
server rss after 4968 peak 1632072
driver rss after 192 peak 368
exit 0/0 sig unavailable/unavailable oom 0 stop unavailable
factor 256 steps 5 conv true
ln 11.453194111901432 wall 14669.851839954004
server rss after 4968 peak 6247836
driver rss after 196 peak 376
exit 0/0 sig unavailable/unavailable oom 0 stop unavailable
factor 512 steps 1 conv false
ln unavailable wall 18054.366886399017
server rss after 4964 peak 19094116
driver rss after 196 peak 376
exit 0/unavailable sig unavailable/15 oom 0 stop wall_budget

run 12 cycle 6 spectral
wall 87.45705144898966 ln 11.450226198838124
verdict meets stop unavailable
