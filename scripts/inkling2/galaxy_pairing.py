import json, math, sqlite3, os
d = json.load(open('/data/www/cesarops/moehist/galaxy/data/inkling-2-mini.json'))
S = [l['share'] for l in d['layers']]
def cos(a, b): return sum(x * y for x, y in zip(a, b)) / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))
n = len(S)
M = [[cos(S[i], S[j]) for j in range(n)] for i in range(n)]
off = [M[i][j] for i in range(n) for j in range(n) if i != j]
off.sort()
print("cos baseline: median %.3f p90 %.3f p99 %.3f" % (off[len(off)//2], off[int(.9*len(off))], off[int(.99*len(off))]))
print("best partner per app (app -> partner cos):")
print(" ".join("%d->%d:%.2f" % (i, max((j for j in range(n) if j != i), key=lambda j: M[i][j]), max(M[i][j] for j in range(n) if j != i)) for i in range(n)))

# per-token replay: overlap of selected sets between apps
R = d['replays'][0]['tokens']
sets = [[set(e for e, w in lay) for lay in t['layers']] for t in R]
def jac(a, b): return len(a & b) / len(a | b)
print("replay tokens", len(R))
print("mean per-token overlap |A&B| (of 8) between apps i,j for looped pairs (phys k: p1-p2, p2-p3, p1-p3):")
for k in range(12):
    a, b, c = 6 + k, 18 + k, 30 + k
    f = lambda x, y: sum(len(s[x] & s[y]) for s in sets) / len(sets)
    print(6 + k, round(f(a, b), 2), round(f(b, c), 2), round(f(a, c), 2))
# temporal: same app, consecutive tokens
tl = [sum(len(sets[t][a] & sets[t - 1][a]) for t in range(1, len(sets))) / (len(sets) - 1) for a in range(n)]
print("consecutive-token overlap per app (of 8):", " ".join("%.1f" % x for x in tl))
# window reuse: fraction of selections already used in last W tokens at same app
for W in (4, 16, 32):
    hit = tot = 0
    for a in range(n):
        for t in range(W, len(sets)):
            recent = set().union(*[sets[u][a] for u in range(t - W, t)])
            hit += len(sets[t][a] & recent); tot += len(sets[t][a])
    print("window %d: %.1f%% of picks were used in the previous %d tokens at the same layer" % (W, 100 * hit / tot, W))

db = os.environ.get("NAUTIBURN_HISTO_DB", "/mnt/raid0/nautiburn-histodb/live-fleet.sqlite")
print("histodb", db, os.path.exists(db))
if os.path.exists(db):
    c = sqlite3.connect("file:%s?mode=ro" % db, uri=True)
    for (name, sql) in c.execute("select name, sql from sqlite_master where type='table'"):
        print("TABLE", name, (sql or '')[:300].replace("\n", " "))
