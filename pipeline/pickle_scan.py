"""Refuse a PyTorch checkpoint whose pickle imports anything beyond tensors, plain containers and NumPy arrays.

The original loaders call torch.load(weights_only=False). This scan runs first, without unpickling, so a file
that could execute code is rejected before it is opened.

    python -m pipeline.pickle_scan checkpoints/*.pt archive/checkpoints/*.pt
"""
import pickletools
import sys
import zipfile

ALLOWED = {
    ("collections", "OrderedDict"),
    ("torch._utils", "_rebuild_tensor_v2"), ("torch._utils", "_rebuild_parameter"),
    ("torch", "FloatStorage"), ("torch", "DoubleStorage"), ("torch", "LongStorage"), ("torch", "IntStorage"),
    ("torch", "ByteStorage"), ("torch", "BoolStorage"), ("torch", "HalfStorage"),
    ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
    ("numpy", "ndarray"), ("numpy", "dtype"),
    # How protocol-2 pickles store NumPy bytes; it only converts text to bytes. Also allowed by weights_only=True.
    ("_codecs", "encode"),
}


def imports(data):
    """Every (module, name) the pickle would import. STACK_GLOBAL takes the two most recent strings."""
    found, strings = set(), []
    for op, arg, _ in pickletools.genops(data):
        if op.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "BINUNICODE8"):
            strings.append(arg)
        elif op.name == "GLOBAL":
            found.add(tuple(arg.split(" ", 1)))
        elif op.name == "STACK_GLOBAL":
            if len(strings) < 2:
                found.add(("?", "?"))
            else:
                found.add((strings[-2], strings[-1]))
        elif op.name == "INST":  # protocol 0: imports like GLOBAL
            found.add(tuple(arg.split(" ", 1)))
    return found


def unsafe(path):
    """Return the disallowed imports in a checkpoint (an empty set means it is safe to unpickle)."""
    with zipfile.ZipFile(path) as z:
        pickles = [n for n in z.namelist() if n.endswith(".pkl")]
        if not pickles:
            return {("?", "no pickle found")}
        return set().union(*(imports(z.read(n)) for n in pickles)) - ALLOWED


def check(path):
    bad = unsafe(path)
    if bad:
        raise RuntimeError(f"Refusing to load {path}: it imports {sorted(bad)}")


if __name__ == "__main__":
    failed = 0
    for p in sys.argv[1:]:
        bad = unsafe(p)
        failed += bool(bad)
        print("REFUSE" if bad else "ok    ", p, sorted(bad) if bad else "")
    sys.exit(1 if failed else 0)
