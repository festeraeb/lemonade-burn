import json
d = json.load(open('/data/www/cesarops/moehist/galaxy/data/inkling-2-mini.json'))
R = d['replays'][0]['tokens']
sets = [[set(e for e, w in lay) for lay in t['layers']] for t in R]
W = [[{e: w for e, w in lay} for lay in t['layers']] for t in R]
N = 48
ov = [[sum(len(s[i] & s[j]) for s in sets) / len(sets) for j in range(N)] for i in range(N)]
print("per-token overlap, best partner per app:")
print(" ".join("%d->%d:%.1f" % (i, max((j for j in range(N) if j != i), key=lambda j: ov[i][j]), max(ov[i][j] for j in range(N) if j != i)) for i in range(N)))
print("Hypothesis B (6+k, 24+k, 36+k): p1p2 p2p3 p1p3 | distinct experts over 3 passes (24 picks) | weight share of reused")
for k in range(12):
    a, b, c = 6 + k, 24 + k, 36 + k
    un = sum(len(s[a] | s[b] | s[c]) for s in sets) / len(sets)
    # fraction of pass-2/3 routing weight on experts already used in pass 1
    rw = tw = 0.0
    for t in range(len(sets)):
        for p in (b, c):
            for e, w in W[t][p].items():
                tw += w
                if e in sets[t][a]: rw += w
    print(6 + k, "%.1f %.1f %.1f | %.1f | %.0f%%" % (ov[a][b], ov[b][c], ov[a][c], un, 100 * rw / tw))
print("weights sample token0 app6:", R[0]['layers'][6])
