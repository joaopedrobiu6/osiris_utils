"""OSIRIS OFFSET_X / OFFSET_T staggering metadata: reading, time shift, coordinates, propagation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from osiris_utils.data.data import OsirisGridFile
from osiris_utils.data.diagnostic import Diagnostic
from osiris_utils.filters import GaussianFilter
from osiris_utils.postprocessing.derivative import Derivative_Diagnostic
from osiris_utils.postprocessing.fft import FFT_Diagnostic
from osiris_utils.postprocessing.field_centering import FieldCentering_Diagnostic
from osiris_utils.postprocessing.filtering import Filtered_Diagnostic
from osiris_utils.postprocessing.mft import MFT_Diagnostic_Average, MFT_Diagnostic_Fluctuations

from .conftest import write_grid_file

DT = 0.05
NDUMP = 100  # file index 10 -> ITER 1000 -> TIME 50.0
NX1, NX2 = 8, 4
GRID_2D = np.array([[0.0, 2.0], [-1.0, 1.0]])  # dx = (0.25, 0.5)


def _series(folder: Path, name: str, *, dim: int = 1, offset_x=None, offset_t=None) -> Diagnostic:
    """Two dumps (indices 0 and 10) of a constant field, read back as a Diagnostic."""
    shape = (NX1,) if dim == 1 else (NX1, NX2)
    grid = None if dim == 1 else GRID_2D
    for idx in (0, 10):
        write_grid_file(
            folder / name / f"{name}-{idx:06d}.h5",
            name=name,
            data=np.full(shape, idx + 1.0),
            iteration=idx,
            dt=DT,
            ndump=NDUMP,
            grid=grid,
            offset_x=offset_x,
            offset_t=offset_t,
        )
    d = Diagnostic()
    d._open_folder(folder / name)
    d._name = name
    return d


# --- reading ----------------------------------------------------------------


def test_grid_file_reads_both_offsets(tmp_path: Path) -> None:
    path = write_grid_file(tmp_path / "e1-000001.h5", name="e1", data=np.zeros(NX1), iteration=1, offset_x=[0.5], offset_t=-0.5)
    f = OsirisGridFile(str(path))
    np.testing.assert_array_equal(f.offset_x, [0.5])
    assert f.offset_x.shape == (1,)
    assert f.offset_t == -0.5


def test_grid_file_without_offsets_gives_none(tmp_path: Path) -> None:
    path = write_grid_file(tmp_path / "e1-000001.h5", name="e1", data=np.zeros(NX1), iteration=1)
    f = OsirisGridFile(str(path))
    assert f.offset_x is None
    assert f.offset_t is None


def test_grid_file_2d_offset_x_array(tmp_path: Path) -> None:
    path = write_grid_file(
        tmp_path / "b3-000001.h5", name="b3", data=np.zeros((NX1, NX2)), iteration=1, grid=GRID_2D, offset_x=[0.5, 0.5], offset_t=0.0
    )
    f = OsirisGridFile(str(path))
    np.testing.assert_array_equal(f.offset_x, [0.5, 0.5])
    assert f.offset_t == 0.0


def test_metadata_free_read_skips_offsets(tmp_path: Path) -> None:
    path = write_grid_file(tmp_path / "e1-000001.h5", name="e1", data=np.zeros(NX1), iteration=1, offset_x=[0.5], offset_t=-0.5)
    f = OsirisGridFile(str(path), metadata=False)
    assert f.offset_x is None and f.offset_t is None


# --- time -------------------------------------------------------------------


def test_time_is_shifted_by_offset_t(tmp_path: Path) -> None:
    d = _series(tmp_path, "j1", offset_x=[0.5], offset_t=-0.5)
    assert d.offset_t == -0.5
    np.testing.assert_array_equal(d.offset_x, [0.5])
    assert d.time_raw(1)[0] == pytest.approx(1000 * DT)  # 50.0, the file's TIME
    assert d.time(1)[0] == pytest.approx((1000 - 0.5) * DT)  # 49.975
    assert d.time(1)[1] == d.time_raw(1)[1]


def test_time_unchanged_without_offset(tmp_path: Path) -> None:
    d = _series(tmp_path, "e1")
    assert d.offset_t is None and d.offset_x is None
    assert d.time(1) == d.time_raw(1)
    assert d.time(1)[0] == pytest.approx(50.0)


def test_time_fallback_without_iteration_axis() -> None:
    d = Diagnostic()
    d.dt, d.ndump, d.offset_t = DT, NDUMP, -0.5
    assert d.time_raw(3)[0] == pytest.approx(3 * DT * NDUMP)
    assert d.time(3)[0] == pytest.approx((3 * NDUMP - 0.5) * DT)


# --- coordinates ------------------------------------------------------------


def test_x_centered_1d(tmp_path: Path) -> None:
    d = _series(tmp_path, "e1", offset_x=[0.5])
    dx = 5.0 / NX1  # conftest's default grid [0, 5]
    np.testing.assert_allclose(d.x_centered, (np.arange(NX1) + 0.5) * dx)
    np.testing.assert_allclose(d.x, np.arange(NX1) * dx)  # x itself is untouched


def test_x_centered_2d(tmp_path: Path) -> None:
    d = _series(tmp_path, "b1", dim=2, offset_x=[0.0, 0.5])
    x1, x2 = d.x_centered
    np.testing.assert_allclose(x1, [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75])
    np.testing.assert_allclose(x2, [-0.75, -0.25, 0.25, 0.75])


def test_x_centered_without_offset_equals_left_edges(tmp_path: Path) -> None:
    d = _series(tmp_path, "e1")
    np.testing.assert_allclose(d.x_centered, d.x)


# --- save -> reload ---------------------------------------------------------


@pytest.mark.parametrize("dim, offset_x", [(1, [0.5]), (2, [0.5, 0.0])])
def test_round_trip_keeps_offsets_without_double_shift(tmp_path: Path, dim: int, offset_x) -> None:
    d = _series(tmp_path / "in", "j1", dim=dim, offset_x=offset_x, offset_t=-0.5)
    d.to_h5(savename="j1", index=[0, 1], path=str(tmp_path / "out"))

    back = Diagnostic()
    back._open_folder(tmp_path / "out")
    assert back.offset_t == -0.5
    np.testing.assert_array_equal(back.offset_x, offset_x)
    assert back.time(1)[0] == pytest.approx(d.time(1)[0]) == pytest.approx(49.975)
    assert back.time_raw(1)[0] == pytest.approx(50.0)


def test_round_trip_without_offsets_writes_none(tmp_path: Path) -> None:
    d = _series(tmp_path / "in", "e1")
    d.to_h5(savename="e1", index=[0, 1], path=str(tmp_path / "out"))
    back = Diagnostic()
    back._open_folder(tmp_path / "out")
    assert back.offset_x is None and back.offset_t is None
    assert back.time(1)[0] == pytest.approx(50.0)


# --- propagation ------------------------------------------------------------


def test_equal_offsets_are_carried(tmp_path: Path) -> None:
    a = _series(tmp_path, "e1", offset_x=[0.0], offset_t=-0.5)
    b = _series(tmp_path, "e2", offset_x=[0.0], offset_t=-0.5)
    for r in (a + b, a * b, a - b, a / b, a**b, -a, abs(a)):
        assert r.offset_t == -0.5
        np.testing.assert_array_equal(r.offset_x, [0.0])
    assert (a + b).time(1)[0] == pytest.approx(49.975)


def test_different_offsets_give_none(tmp_path: Path) -> None:
    e = _series(tmp_path, "e1", offset_x=[0.5], offset_t=0.0)
    j = _series(tmp_path, "j1", offset_x=[0.5], offset_t=-0.5)
    b = _series(tmp_path, "b2", offset_x=[0.0], offset_t=0.0)
    ej = e * j
    assert ej.offset_t is None  # never one input's offset over the other's
    np.testing.assert_array_equal(ej.offset_x, [0.5])
    assert ej.time(1) == ej.time_raw(1)
    eb = e + b
    assert eb.offset_x is None
    assert eb.offset_t == 0.0
    # one side missing the attribute counts as a disagreement
    plain = _series(tmp_path, "e3")
    assert (j * plain).offset_t is None and (j * plain).offset_x is None


def test_scalar_operand_is_ignored(tmp_path: Path) -> None:
    j = _series(tmp_path, "j1", offset_x=[0.5], offset_t=-0.5)
    for r in (2.0 * j, j + 1.0, j / 3.0, 1.0 - j, j**2):
        assert r.offset_t == -0.5
        np.testing.assert_array_equal(r.offset_x, [0.5])


def test_eager_arithmetic_also_combines(tmp_path: Path) -> None:
    e = _series(tmp_path, "e1", offset_t=0.0)
    j = _series(tmp_path, "j1", offset_t=-0.5)
    e.load_all(use_parallel=False)
    j.load_all(use_parallel=False)
    assert (e + j).offset_t is None


def test_postprocess_offsets(tmp_path: Path) -> None:
    j = _series(tmp_path, "j1", offset_x=[0.5], offset_t=-0.5)
    # point-preserving operations keep both offsets
    for wrapped in (
        Derivative_Diagnostic(j, "x1"),
        Derivative_Diagnostic(j, "t", stencil=[-1, 0, 1]),
        Filtered_Diagnostic(j, GaussianFilter(1.0), periodic_axes=()),
    ):
        np.testing.assert_array_equal(wrapped.offset_x, [0.5])
        assert wrapped.offset_t == -0.5

    b3 = _series(tmp_path, "b3", dim=2, offset_x=[0.5, 0.5], offset_t=0.0)
    for wrapped in (MFT_Diagnostic_Average(b3, 2), MFT_Diagnostic_Fluctuations(b3, 2)):
        np.testing.assert_array_equal(wrapped.offset_x, [0.5, 0.5])
        assert wrapped.offset_t == 0.0

    # spatial FFT: x offset meaningless in k-space, frames keep their time
    fft_x = FFT_Diagnostic(j, 1)
    assert fft_x.offset_x is None and fft_x.offset_t == -0.5
    fft_t = FFT_Diagnostic(j, 0)
    assert fft_t.offset_t is None
    np.testing.assert_array_equal(fft_t.offset_x, [0.5])


def test_field_centering_moves_offset_half_a_cell(tmp_path: Path) -> None:
    # native Yee: E1 at +1/2 along x1, B3 at +1/2 along x1 and x2 (2D)
    e1 = _series(tmp_path, "e1", offset_x=[0.5], offset_t=0.0)
    np.testing.assert_array_equal(FieldCentering_Diagnostic(e1).offset_x, [0.0])
    b3 = _series(tmp_path, "b3", dim=2, offset_x=[0.5, 0.5], offset_t=0.0)
    centered = FieldCentering_Diagnostic(b3)
    np.testing.assert_array_equal(centered.offset_x, [0.0, 0.0])
    np.testing.assert_array_equal(b3.offset_x, [0.5, 0.5])  # input untouched
    np.testing.assert_allclose(centered.x_centered[0], b3.x[0])
    assert FieldCentering_Diagnostic(_series(tmp_path, "e2")).offset_x is None
