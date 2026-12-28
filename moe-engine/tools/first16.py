#!/usr/bin/env python3
"""Lists experts 0 to 15 of every expert layer, for prune_m5_v1.py. Which 16 does not matter:
they only make the file small enough to quantize, and the slot file replaces them later.
usage: first16.py MODEL.gguf OUT.json"""
import json, sys
import prune_m5_v1 as P
G = P.parse(sys.argv[1]); ne = P.ekey(G)[2]
layers = sorted({P.kind(t, ne)[1] for t in G["T"] if P.kind(t, ne)[0]})
json.dump(dict(K=16, ne=ne, layers={str(l): list(range(16)) for l in layers}), open(sys.argv[2], "w"))
print("layers", len(layers), "experts", ne)
