"""Summarize PROFILE_MTP dumps. usage: pm_an.py prof.txt nm.txt [dump_index]"""
import sys, collections
lines = open(sys.argv[1]).read().split('\n')
syms = {}
base = None
for l in open(sys.argv[2]):
    p = l.split()
    if len(p) == 3:
        syms[int(p[0], 16)] = p[2]
        if p[2] == 'sass_begin':
            base = int(p[0], 16)
off2name = {a - base: n for a, n in syms.items() if not n.startswith('sass_')}
# split into dumps
dumps, cur = [], None
for l in lines:
    if l.startswith('PM '):
        cur = {'hdr': l, 'pp': [], 'pk': []}
        dumps.append(cur)
    elif cur and l.startswith('PP '):
        cur['pp'].append(list(map(int, l.split()[1:])))
    elif cur and l.startswith('PK '):
        cur['pk'].append(list(map(int, l.split()[1:])))
want = sys.argv[3:] and [int(sys.argv[3])] or range(1, len(dumps))   # skip first (prefill/warmup mix)
pools = ['verify', 'draft0', 'draft1', 'rst0', 'rst1', 'rst2', 'rst3']
R = T = 0
pool_busy = collections.Counter(); pool_gap = collections.Counter(); pool_runs = collections.Counter(); pool_n = {}
kern = collections.Counter(); kcnt = collections.Counter(); slot = collections.Counter()
for d in [dumps[i] for i in want]:
    h = d['hdr'].split(); R += int(h[2]); T += int(h[4])
    for pid, runs, busy, gap, n in d['pp']:
        pool_busy[pid] += busy; pool_gap[pid] += gap; pool_runs[pid] += runs; pool_n[pid] = n
    for pid, i, kid, ns in d['pk']:
        nm = off2name.get(kid, hex(kid))
        kern[(pid, nm)] += ns; kcnt[(pid, nm)] += 1; slot[(pid, i, nm)] += ns
print(f"dumps {list(want)}  rounds {R}  tokens {T}  tok/round {T/R:.2f}")
tot_busy = sum(pool_busy.values()); tot_gap = sum(pool_gap.values())
print(f"per round: GPU busy {tot_busy/R/1e3:.1f} us, gaps (host+launch) {tot_gap/R/1e3:.1f} us,"
      f" => {(tot_busy+tot_gap)/R/1e3:.1f} us/round = {T/((tot_busy+tot_gap)/1e9):.0f} tok/s ceiling")
for pid in sorted(pool_runs):
    r = pool_runs[pid] or 1
    print(f"  {pools[pid]:7s} runs {pool_runs[pid]:5d} qmds {pool_n[pid]:4d}  busy {pool_busy[pid]/r/1e3:8.1f} us/run"
          f"  gap {pool_gap[pid]/r/1e3:6.1f} us/run  per-round {pool_busy[pid]/R/1e3:7.1f}+{pool_gap[pid]/R/1e3:5.1f} us")
print("\nTop kernels by per-round time (all pools):")
agg = collections.Counter(); acnt = collections.Counter()
for (pid, nm), ns in kern.items():
    agg[nm] += ns; acnt[nm] += kcnt[(pid, nm)]
for nm, ns in agg.most_common(25):
    print(f"  {nm:40s} {ns/R/1e3:8.1f} us/round  {100*ns/tot_busy:5.1f}%  launches/round {acnt[nm]/len(want):5.0f}"
          f"  avg {ns/R/(acnt[nm]/len(want))/1e3:6.2f} us")
print("\nPer pool top kernels:")
for pid in sorted(pool_runs):
    r = pool_runs[pid] or 1
    items = sorted(((ns, nm) for (p, nm), ns in kern.items() if p == pid), reverse=True)[:8]
    print(f"  [{pools[pid]}]")
    for ns, nm in items:
        print(f"     {nm:40s} {ns/r/1e3:8.1f} us/run  x{kcnt[(pid, nm)]//len(want)}")
