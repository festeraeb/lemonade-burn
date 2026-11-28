import json, math, sys
d = json.load(open('/data/www/cesarops/moehist/galaxy/data/inkling-2-mini.json'))
L = d['layers']; S = [l['share'] for l in L]

def cover(s, p):
    t = sorted(s, reverse=True); c = 0
    for i, x in enumerate(t):
        c += x
        if c >= p: return i + 1
    return len(t)

def ent(s): return math.exp(-sum(x * math.log(x) for x in s if x > 0))

def phys(a):
    if a < 6: return a, 0
    if a < 42: return 6 + (a - 6) % 12, (a - 6) // 12
    return a - 24, 0

def cos(a, b): return sum(x * y for x, y in zip(a, b)) / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))

print("app phys pass  n50 n80 n90 n95 eff")
for a, s in enumerate(S):
    p, ps = phys(a)
    print("%3d %4d %4d  %3d %3d %3d %3d %5.1f" % (a, p, ps, cover(s, .5), cover(s, .8), cover(s, .9), cover(s, .95), ent(s)))
print("looped phys: cos(p1,p2) cos(p2,p3) cos(p1,p3) | cos(app a, app a+1)")
for k in range(12):
    a, b, c = S[6 + k], S[18 + k], S[30 + k]
    print(6 + k, round(cos(a, b), 3), round(cos(b, c), 3), round(cos(a, c), 3), '|', round(cos(S[6 + k], S[7 + k]), 3))
R = d['replays']
print("replays", len(R), "tokens", sum(len(r['tokens']) for r in R))
t = R[0]['tokens'][0]
print("token keys", list(t.keys()), "layers per token", len(t['layers']))
print("links entry keys", list(d['links'][0].keys()), "n links", len(d['links']))
