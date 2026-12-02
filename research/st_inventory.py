"""List the tensors of a .safetensors file from its header only (no tensor data read). Usage: st_inventory.py <file> [depth]"""
import collections, json, struct, sys

def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))

if __name__ == "__main__":
    h = header(sys.argv[1]); depth = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    meta = h.pop("__metadata__", None)
    if meta: print("metadata:", str(meta)[:300])
    g = collections.Counter(); gb = collections.Counter(); dts = collections.defaultdict(set)
    for k, v in h.items():
        n = 1
        for s in v["shape"]: n *= s
        key = ".".join(k.split(".")[:depth])
        g[key] += n; gb[key] += v["data_offsets"][1] - v["data_offsets"][0]; dts[key].add(v["dtype"])
    print(f"{len(h)} tensors, {sum(g.values()):,} values, {sum(gb.values()) / 1e9:.3f} GB")
    for k, b in gb.most_common(40):
        print(f"  {b / 1e6:10.1f} MB  {g[k] / 1e6:10.2f} M values  {sorted(dts[k])}  {k}")
