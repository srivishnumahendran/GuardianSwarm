"""The checkpoint scan accepts plain weights and refuses anything that could run code."""
import io
import os
import pickle
import zipfile
from collections import OrderedDict
from pathlib import Path

import pytest

from pipeline.pickle_scan import imports, unsafe

ROOT = Path(__file__).resolve().parents[1]


def archive(tmp_path, payload):
    path = tmp_path / "x.pt"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("x/data.pkl", payload)
    return path


class Evil:
    def __reduce__(self):
        return (os.system, ("echo pwned",))


def test_code_execution_is_refused(tmp_path):
    for protocol in (0, 2, 4):
        assert ("posix", "system") in unsafe(archive(tmp_path, pickle.dumps(Evil(), protocol=protocol))) or \
               ("os", "system") in unsafe(archive(tmp_path, pickle.dumps(Evil(), protocol=protocol)))


def test_plain_containers_pass(tmp_path):
    from collections import OrderedDict
    assert not unsafe(archive(tmp_path, pickle.dumps(OrderedDict(a=[1, 2.0, "x"]), protocol=2)))
    assert imports(pickle.dumps({"a": 1})) == set()


def test_a_file_without_a_pickle_is_refused(tmp_path):
    path = tmp_path / "y.pt"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("readme", "hi")
    assert unsafe(path)


@pytest.mark.parametrize("path", sorted(ROOT.glob("checkpoints/*.pt")) + sorted(ROOT.glob("archive/checkpoints/*.pt")), ids=lambda p: p.name)
def test_packaged_checkpoints_are_plain_weights(path):
    assert unsafe(path) == set()


def test_memoised_names_are_followed(tmp_path):
    """Protocol 4+ fetches repeated module names from the memo; the scan must resolve them, not guess."""
    np = pytest.importorskip("numpy")
    payload = pickle.dumps({"a": np.arange(3, dtype=np.uint32), "b": np.zeros(2), "c": np.float64(1)}, protocol=4)
    assert imports(payload) <= {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
                                ("numpy", "ndarray"), ("numpy", "dtype"), ("numpy.core.multiarray", "scalar"),
                                ("numpy._core.multiarray", "scalar")}
    assert not unsafe(archive(tmp_path, payload))


def test_hidden_import_after_memo_reuse_is_caught(tmp_path):
    payload = pickle.dumps([OrderedDict(), OrderedDict(), Evil()], protocol=4)
    assert unsafe(archive(tmp_path, payload)) & {("posix", "system"), ("os", "system")}
