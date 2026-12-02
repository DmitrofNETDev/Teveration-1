"""List every tensor of a PyTorch .pt checkpoint (zip format) without importing torch: name, dtype, shape, bytes.
Usage: python -I pt_inventory.py <file.pt> [--json out.json]"""
import collections, json, pickle, sys, zipfile

SIZES = {"FloatStorage": ("float32", 4), "HalfStorage": ("float16", 2), "BFloat16Storage": ("bfloat16", 2),
         "DoubleStorage": ("float64", 8), "LongStorage": ("int64", 8), "IntStorage": ("int32", 4),
         "ByteStorage": ("uint8", 1), "CharStorage": ("int8", 1), "BoolStorage": ("bool", 1), "ShortStorage": ("int16", 2)}


class T:  # a tensor's metadata
    def __init__(self, dtype, itemsize, shape):
        self.dtype, self.itemsize, self.shape = dtype, itemsize, tuple(shape)
        n = 1
        for s in self.shape:
            n *= s
        self.numel = n
        self.nbytes = n * itemsize


class StorageType:
    def __init__(self, name):
        self.name = name


def _rebuild_tensor_v2(storage, offset, size, stride, requires_grad=False, hooks=None, metadata=None):
    dtype, itemsize = storage
    return T(dtype, itemsize, size)


def _rebuild_parameter(data, requires_grad, hooks):
    return data


class U(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return _rebuild_tensor_v2
        if module == "torch._utils" and name == "_rebuild_parameter":
            return _rebuild_parameter
        if module == "torch" and name.endswith("Storage"):
            return StorageType(name)
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        raise pickle.UnpicklingError(f"refusing {module}.{name}")

    def persistent_load(self, pid):
        # ('storage', storage_type, key, location, numel)
        return SIZES[pid[1].name]


def flatten(obj, prefix=""):
    if isinstance(obj, T):
        yield prefix, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from flatten(v, f"{prefix}/{k}" if prefix else str(k))
    else:
        yield prefix, obj


def inventory(path):
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.endswith("data.pkl"))
        with z.open(name) as f:
            return list(flatten(U(f).load()))


if __name__ == "__main__":
    items = inventory(sys.argv[1])
    rows = []
    for k, v in items:
        if isinstance(v, T):
            rows.append({"name": k, "dtype": v.dtype, "shape": list(v.shape), "numel": v.numel, "bytes": v.nbytes})
        else:
            print(f"# non-tensor {k}: {type(v).__name__} {str(v)[:80]}")
    if "--json" in sys.argv:
        json.dump(rows, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=0)
    tot = sum(r["bytes"] for r in rows)
    print(f"{len(rows)} tensors, {sum(r['numel'] for r in rows):,} values, {tot / 1e9:.3f} GB")
    top = collections.Counter()
    for r in rows:
        top[r["name"].split("/")[0] + " [" + r["dtype"] + "]"] += r["bytes"]
    for k, b in top.most_common():
        print(f"  {b / 1e6:10.1f} MB  {k}")
