import json
d = json.load(open('/data/www/cesarops/moehist/galaxy/data/inkling-2-mini.json'))
S = [l['share'] for l in d['layers']]
def phys(a):
    if a < 24: return a
    return 6 + (a - 24) % 12
# expected uses per token of (physical layer, expert): sum over apps of share*8
use = {}
for a, s in enumerate(S):
    p = phys(a)
    for e, x in enumerate(s):
        use[(p, e)] = use.get((p, e), 0) + 8 * x
total = 48 * 8
ranked = sorted(use.items(), key=lambda kv: -kv[1])
MB = 4.48  # NVFP4 expert: (2304*2304 + 1152*2304) * 4.5 bits
print("static GPU-resident experts (ranked by expected uses/token, loop passes summed)")
for n in (64, 128, 256, 384, 450, 512, 768, 1024):
    cov = sum(v for k, v in ranked[:n]) / total
    print("  %4d experts = %5.2f GB  -> %4.1f%% of expert computations hit GPU" % (n, n * MB / 1024, 100 * cov))
by_layer = {}
for (p, e), v in ranked[:450]:
    by_layer[p] = by_layer.get(p, 0) + 1
print("layer mix of top-450:", dict(sorted(by_layer.items())))
# uniform baseline for comparison
print("uniform baseline 450/3072 = %.1f%%" % (100 * 450 / 3072))
