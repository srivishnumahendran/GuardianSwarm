"""The restricted loader reads every packaged checkpoint and refuses what the full unpickler would run."""
import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from pipeline.safe_load import load_checkpoint  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = sorted(ROOT.glob("checkpoints/*.pt")) + sorted(ROOT.glob("archive/checkpoints/*.pt"))


class Evil:
    def __reduce__(self):
        return (os.system, ("echo pwned",))


def save(tmp_path, obj, name="x.pt"):
    path = tmp_path / name
    torch.save(obj, path)  # protocol 2, as torch.save writes by default
    return path


def test_plain_weights_and_numeric_arrays_load(tmp_path):
    saved = {"w": torch.ones(2, 3), "steps": np.arange(4, dtype=np.uint32), "x": np.float64(1.5)}
    loaded = load_checkpoint(save(tmp_path, saved))
    assert torch.equal(loaded["w"], saved["w"]) and loaded["steps"].tolist() == [0, 1, 2, 3]


def test_code_and_object_arrays_are_refused(tmp_path):
    with pytest.raises(Exception):
        load_checkpoint(save(tmp_path, {"x": Evil()}, "evil.pt"))
    with pytest.raises(Exception):
        load_checkpoint(save(tmp_path, {"x": np.array([{"a": 1}], dtype=object)}, "obj.pt"))


@pytest.mark.skipif(not WEIGHTS, reason="weights are not in the repository")
@pytest.mark.parametrize("path", WEIGHTS, ids=lambda p: p.name)
def test_every_packaged_checkpoint_loads(path):
    assert isinstance(load_checkpoint(path), dict)
