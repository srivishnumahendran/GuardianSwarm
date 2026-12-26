"""Refuse a PyTorch checkpoint whose pickle imports anything beyond tensors, plain containers and NumPy arrays.

Checkpoints are loaded with PyTorch's restricted unpickler (pipeline.safe_load); this scan runs before that,
without unpickling, as a second and independent check.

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


STRINGS = {"SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "BINUNICODE8", "STRING", "BINSTRING", "SHORT_BINSTRING"}
MARK = object()


def imports(data):
    """Every (module, name) the pickle would import.

    Follows the unpickler's stack and memo symbolically, so STACK_GLOBAL gets the strings it would really receive,
    including strings fetched back from the memo. Anything it cannot resolve is reported as ("?", "?"), which is
    refused.
    """
    found, stack, memo = set(), [], {}

    def pop():
        return stack.pop() if stack else None

    for op, arg, _ in pickletools.genops(data):
        name = op.name
        if name in STRINGS:
            stack.append(arg)
        elif name == "MEMOIZE":
            memo[len(memo)] = stack[-1] if stack else None
        elif name in ("PUT", "BINPUT", "LONG_BINPUT"):
            memo[arg] = stack[-1] if stack else None
        elif name in ("GET", "BINGET", "LONG_BINGET"):
            stack.append(memo.get(arg))
        elif name == "STACK_GLOBAL":
            qualname, module = pop(), pop()
            found.add((module, qualname) if isinstance(module, str) and isinstance(qualname, str) else ("?", "?"))
            stack.append(None)
        else:
            if name in ("GLOBAL", "INST"):  # protocol 0-1 imports, "module name" in the argument
                found.add(tuple(arg.split(" ", 1)))
            before = op.stack_before
            if pickletools.markobject in before:
                while stack and stack[-1] is not MARK:
                    stack.pop()
                pop()  # the mark itself
                for _ in range(before.index(pickletools.markobject)):
                    pop()
            else:
                for _ in before:
                    pop()
            stack.extend(MARK if x is pickletools.markobject else None for x in op.stack_after)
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
