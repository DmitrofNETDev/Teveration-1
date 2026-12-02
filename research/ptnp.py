"""Read tensors of a PyTorch .pt checkpoint (zip format) as numpy arrays, without torch.
    from ptnp import open_pt;  ck = open_pt(path);  ck.names();  ck["ema/z_pos"]"""
import collections, pickle, zipfile
import numpy as np

DT = {"FloatStorage": np.float32, "HalfStorage": np.float16, "DoubleStorage": np.float64, "LongStorage": np.int64,
      "IntStorage": np.int32, "ByteStorage": np.uint8, "CharStorage": np.int8, "BoolStorage": np.bool_, "ShortStorage": np.int16}


class Ref:
    def __init__(self, st, key, offset, shape, stride):
        self.st, self.key, self.offset, self.shape, self.stride = st, key, offset, tuple(shape), tuple(stride)


class ST:
    def __init__(self, name):
        self.name = name


class U(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return lambda storage, offset, size, stride, *a, **k: Ref(storage[0], storage[1], offset, size, stride)
        if module == "torch._utils" and name == "_rebuild_parameter":
            return lambda data, *a: data
        if module == "torch" and name.endswith("Storage"):
            return ST(name)
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        raise pickle.UnpicklingError(f"refusing {module}.{name}")

    def persistent_load(self, pid):
        return (pid[1].name, pid[2])


def _flat(o, p=""):
    if isinstance(o, Ref):
        yield p, o
    elif isinstance(o, dict):
        for k, v in o.items():
            yield from _flat(v, f"{p}/{k}" if p else str(k))


class open_pt:
    def __init__(self, path):
        self.z = zipfile.ZipFile(path)
        pkl = next(n for n in self.z.namelist() if n.endswith("data.pkl"))
        self.root = pkl[: -len("data.pkl")]
        with self.z.open(pkl) as f:
            self.refs = dict(_flat(U(f).load()))

    def names(self):
        return list(self.refs)

    def __getitem__(self, name):
        r = self.refs[name]
        dt = np.dtype(DT[r.st])
        n = int(np.prod(r.shape)) if r.shape else 1
        buf = self.z.read(f"{self.root}data/{r.key}")
        a = np.frombuffer(buf, dtype=dt, count=n, offset=r.offset * dt.itemsize)
        return a.reshape(r.shape)
