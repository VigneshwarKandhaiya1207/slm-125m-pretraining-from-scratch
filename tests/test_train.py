import numpy as np
from pathlib import Path

from train import WindowDataset


def _write_bin(path: Path, n_windows: int, seq_len: int, start: int = 0):
    data = np.arange(start, start + n_windows * seq_len, dtype=np.uint16)
    data.tofile(path)


def test_window_dataset_reads_across_two_files(tmp_path):
    seq_len = 4
    _write_bin(tmp_path / "a.bin", n_windows=3, seq_len=seq_len, start=0)
    _write_bin(tmp_path / "b.bin", n_windows=2, seq_len=seq_len, start=100)
    ds = WindowDataset(str(tmp_path), seq_len)

    assert ds.total_windows == 5
    # First window of file a: [0,1,2,3]
    assert list(ds.get_window(0)) == [0, 1, 2, 3]
    # Last window of file a: [8,9,10,11]
    assert list(ds.get_window(2)) == [8, 9, 10, 11]
    # First window of file b (global index 3): [100,101,102,103]
    assert list(ds.get_window(3)) == [100, 101, 102, 103]


def test_window_dataset_ignores_trailing_partial_window(tmp_path):
    # 9 tokens with seq_len 4 -> 2 full windows, 1 leftover token dropped.
    (np.arange(9, dtype=np.uint16)).tofile(tmp_path / "a.bin")
    ds = WindowDataset(str(tmp_path), 4)
    assert ds.total_windows == 2


from train import get_lr


def test_lr_warmup_start_is_near_zero():
    assert get_lr(0, 200, 4000, 6e-4, 6e-5) == 0.0


def test_lr_peaks_at_end_of_warmup():
    assert abs(get_lr(200, 200, 4000, 6e-4, 6e-5) - 6e-4) < 1e-12


def test_lr_floor_after_total():
    assert get_lr(5000, 200, 4000, 6e-4, 6e-5) == 6e-5


def test_lr_is_monotonically_decreasing_in_cosine_phase():
    xs = [get_lr(t, 200, 4000, 6e-4, 6e-5) for t in range(200, 4000, 200)]
    assert all(a >= b for a, b in zip(xs, xs[1:]))
    assert xs[0] > xs[-1]
