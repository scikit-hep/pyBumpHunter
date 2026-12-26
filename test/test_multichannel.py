"""Tests for multi-channel scans, and for results that must not change.

Multi-channel scans in 1D and 2D are checked against the equivalent single
channel scan. The remaining tests check that a scan gives the same answer
whatever the number of workers, whether or not the input is already binned,
and when it is repeated.
"""

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
import uproot as upr

import pyBumpHunter as BH

DATA = Path(__file__).resolve().parents[1] / "data" / "data.root"

PARAMS_1D = dict(
    rang=[0, 20],
    width_min=2,
    width_max=6,
    width_step=1,
    scan_step=1,
    npe=100,
    nworker=1,
    seed=666,
)

PARAMS_2D = dict(
    rang=[[0, 25], [0, 25]],
    width_min=[2, 2],
    width_max=[3, 3],
    width_step=[1, 1],
    scan_step=[1, 1],
    bins=[20, 20],
    npe=50,
    nworker=1,
    seed=666,
    use_sideband=True,
)

# Validated against the single channel case in test_BumpHunter.py
EXPECTED_LOC = 16
EXPECTED_WIDTH = 4


@pytest.mark.parametrize("multi_chan", [False, True])
def test_scan_bounds_use_positive_reference_bins(multi_chan):
    hunter = BH.BumpHunter1D(bins=np.arange(5), width_min=2, width_max=2, scan_step=1)
    data = np.array([20, 6, 4, 1])
    bkg = np.array([-1, 2, 2, -1])
    if multi_chan:
        data, bkg = [data, data], [bkg, bkg]

    hunter.bump_scan(data, bkg, is_hist=True, do_pseudo=False, multi_chan=multi_chan)

    # Only the two middle bins are inside the scan range.
    np.testing.assert_array_equal(hunter.min_loc_ar[0], [1, 1] if multi_chan else 1)
    for pvalues in hunter.res_ar.flat:
        assert pvalues.size == 1


@pytest.mark.parametrize("multi_chan", [False, True])
def test_scan_rejects_reference_without_positive_bins(multi_chan):
    hunter = BH.BumpHunter1D(bins=np.arange(5), width_min=2, width_max=2)
    data = np.ones(4)
    bkg = np.array([0, -1, 0, -1])
    if multi_chan:
        data, bkg = [data, data], [np.ones(4), bkg]

    with pytest.raises(ValueError, match="no positive bin"):
        hunter.bump_scan(
            data, bkg, is_hist=True, do_pseudo=False, multi_chan=multi_chan
        )


@pytest.mark.parametrize("narrow_channel", [0, 1])
@pytest.mark.parametrize("use_sideband", [False, True])
def test_no_combined_bump_when_one_channel_has_no_window(narrow_channel, use_sideband):
    hunter = BH.BumpHunter1D(
        bins=np.arange(5), width_min=2, width_max=2, use_sideband=use_sideband
    )
    data = np.array([20, 6, 4, 1])
    # Leave a third positive bin for sideband normalization when requested.
    bkg = [np.array([-1, 2, 2, 2 if use_sideband else -1])] * 2
    bkg[narrow_channel] = np.array([-1, 2, -1, -1])

    hunter.bump_scan([data, data], bkg, is_hist=True, do_pseudo=False, multi_chan=True)

    # The other channel still has a local excess, but there is no overlap.
    np.testing.assert_array_equal(hunter.res_ar[narrow_channel, 0], [1.0])
    assert hunter.res_ar[1 - narrow_channel, 0][0] < 1
    np.testing.assert_array_equal(hunter.min_Pval_ar[0], [1, 1])
    np.testing.assert_array_equal(hunter.signal_eval, [0, 0])
    assert hunter.t_ar[0] == 0
    assert hunter.norm_scale is None
    np.testing.assert_array_equal(hunter.min_loc_ar[0], [1, 1])
    assert hunter.min_width_ar[0][narrow_channel] == 1


@pytest.mark.parametrize("reverse", [False, True])
def test_disjoint_windows_with_negative_leading_bin(reverse, tmp_path):
    hunter = BH.BumpHunter1D(bins=np.arange(5), width_min=1, width_max=1)
    data = [np.array([1, 1, 31, 1]), np.array([1, 1, 1, 25])]
    bkg = [np.full(4, 2), np.array([-1, 2, 2, 2])]
    if reverse:
        data.reverse()
        bkg.reverse()
    # The first two peaks touch at 3. The last channel still needs a local scan.
    data.append(np.array([1, 1, 20, 1]))
    bkg.append(np.full(4, 2))
    hunter.bump_scan(data, bkg, is_hist=True, do_pseudo=False, multi_chan=True)

    assert "No common scan window" in hunter.bump_info(data, is_hist=True)
    np.testing.assert_array_equal(hunter.min_Pval_ar[0], [1, 1, 1])
    np.testing.assert_array_equal(hunter.signal_eval, [0, 0, 0])
    np.testing.assert_array_equal(hunter.min_loc_ar[0] + hunter.min_width_ar[0], 4)
    assert hunter.res_ar[2, 0][2] < 1
    plot = tmp_path / "disjoint.svg"
    hunter.plot_bump(data, bkg, is_hist=True, chan=1, filename=plot)
    assert "BUMP" not in plot.read_text(encoding="utf-8")


def test_oversized_width_does_not_discard_valid_windows():
    hunter = BH.BumpHunter1D(bins=np.arange(5), width_min=2, width_max=3)
    data = np.array([20, 6, 4, 1])
    bkg = np.array([-1, 2, 2, -1])

    hunter.bump_scan(
        [data, data], [bkg, bkg], is_hist=True, do_pseudo=False, multi_chan=True
    )

    np.testing.assert_array_equal(hunter.min_width_ar[0], [2, 2])
    np.testing.assert_array_equal(hunter.min_loc_ar[0], [1, 1])
    assert hunter.t_ar[0] > 0
    for pvalues in hunter.res_ar[:, 1]:
        np.testing.assert_array_equal(pvalues, [1.0])


@pytest.mark.parametrize("sideband_width", [2, 3])
def test_sidebands_leave_no_common_window(sideband_width):
    hunter = BH.BumpHunter1D(
        bins=np.arange(5),
        width_min=1,
        width_max=2,
        use_sideband=True,
        sideband_width=sideband_width,
    )
    data = [np.array([1, 3, 10, 7]), np.array([2, 2, 15, 6])]
    bkg = [np.array([0, 0, 2, 2]), np.full(4, 2)]
    hunter.bump_scan(data, bkg, is_hist=True, do_pseudo=False, multi_chan=True)

    info = hunter.bump_info(data, is_hist=True)
    assert "No common scan window" in info
    assert "Combined bump edges" not in info
    np.testing.assert_array_equal(hunter.min_Pval_ar[0], [1, 1])
    np.testing.assert_array_equal(hunter.min_width_ar[0], [0, 0])
    assert np.all((0 <= hunter.min_loc_ar[0]) & (hunter.min_loc_ar[0] <= 4))
    assert hunter.t_ar[0] == 0
    assert hunter.norm_scale is None

    restored = BH.BumpHunter1D()
    restored.load_state(hunter.save_state())
    assert restored.bump_info(data, is_hist=True) == info


@pytest.mark.parametrize("chan", [0, 1])
@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive:UserWarning")
def test_plot_bump_uses_channel_counts_and_common_edges(chan):
    edges = [[0, 1, 2, 3, 4], [0, 2, 4, 6, 8]]
    hunter = BH.BumpHunter1D(bins=edges, width_min=1, width_max=1)
    data = [np.array([1, 2, 10, 3]), np.array([2, 13, 3, 4])]
    bkg = [np.full(4, 2), np.full(4, 3)]
    hunter.bump_scan(data, bkg, is_hist=True, do_pseudo=False, multi_chan=True)

    hunter.plot_bump(data, bkg, is_hist=True, chan=chan)
    distribution, significance = plt.gcf().axes
    points = distribution.lines[0]
    bins = np.asarray(edges[chan])
    np.testing.assert_array_equal(points.get_xdata(), (bins[:-1] + bins[1:]) / 2)
    np.testing.assert_array_equal(points.get_ydata(), data[chan])
    # The best intervals [2, 3] and [2, 4] overlap on [2, 3] in both plots.
    np.testing.assert_array_equal(
        [line.get_xdata() for line in significance.lines], [[2, 2], [3, 3]]
    )


def test_plot_bump_without_window_then_valid_scan(tmp_path):
    hunter = BH.BumpHunter1D(
        bins=[[0, 1, 2, 3, 4], [0, 1, 2, 3, 4]],
        width_min=1,
        width_max=2,
        use_sideband=True,
        sideband_width=2,
    )
    data = [np.array([1, 3, 10, 7]), np.array([2, 2, 15, 6])]
    bkg = [np.array([0, 0, 2, 2]), np.full(4, 2)]
    hunter.bump_scan(data, bkg, is_hist=True, do_pseudo=False, multi_chan=True)
    empty = tmp_path / "no_window.svg"
    hunter.plot_bump(
        [d.tolist() for d in data],
        [b.tolist() for b in bkg],
        is_hist=True,
        filename=empty,
    )
    assert "BUMP" not in empty.read_text(encoding="utf-8")

    hunter.sideband_width = 1
    bkg = [np.full(4, 2), np.full(4, 2)]
    hunter.bump_scan(data, bkg, is_hist=True, do_pseudo=False, multi_chan=True)
    assert "Combined bump edges : [2, 3]" in hunter.bump_info(data, is_hist=True)
    valid = tmp_path / "valid.svg"
    hunter.plot_bump(data, bkg, is_hist=True, filename=valid)
    assert "BUMP" in valid.read_text(encoding="utf-8")


@pytest.mark.parametrize("multi_chan", [False, True])
@pytest.mark.parametrize("left_edge", [0, -1])
@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive:UserWarning")
def test_tomography_starts_after_sideband(multi_chan, left_edge):
    hunter = BH.BumpHunter1D(
        bins=np.arange(7), width_min=1, width_max=1, use_sideband=True, sideband_width=1
    )
    data = np.array([0, 2, 2, 15, 2, 2])
    bkg = np.array([left_edge, 2, 2, 2, 2, 2])
    if multi_chan:
        data, bkg = [data, data], [bkg, bkg]
    hunter.bump_scan(data, bkg, is_hist=True, do_pseudo=False, multi_chan=multi_chan)

    hunter.plot_tomography(bkg, is_hist=True)
    (interval,) = plt.gca().lines
    np.testing.assert_array_equal(interval.get_xdata(), [3, 4])
    np.testing.assert_allclose(interval.get_ydata(), np.min(hunter.min_Pval_ar[0]))


def test_tomography_skips_missing_window_at_last_bin(tmp_path):
    hunter = BH.BumpHunter1D(bins=np.arange(5), width_min=2, width_max=2)
    data = [np.array([1, 3, 10, 7]), np.array([2, 2, 15, 6])]
    bkg = [np.array([0, 0, 0, 2]), np.array([0, 2, 2, 0])]
    hunter.bump_scan(data, bkg, is_hist=True, do_pseudo=False, multi_chan=True)

    out = tmp_path / "last_bin.png"
    hunter.plot_tomography(bkg, is_hist=True, chan=0, filename=out)
    assert out.stat().st_size > 0


@pytest.fixture(autouse=True)
def _headless():
    matplotlib.use("Agg")
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def data_bkg_1d():
    with upr.open(DATA) as f:
        data = f["data"].arrays(library="np")["data"]
        bkg = f["bkg"].arrays(library="np")["bkg"]
    return data, bkg


@pytest.fixture(scope="module")
def data_bkg_2d():
    rng = np.random.default_rng(42)
    bkg = rng.exponential(scale=[4, 4], size=(200_000, 2))
    data = np.concatenate(
        [
            rng.exponential(scale=[4, 4], size=(20_000, 2)),
            rng.multivariate_normal(
                mean=[6.0, 7.0], cov=[[3, 0.5], [0.5, 3]], size=200
            ),
        ]
    )
    return data, bkg


@pytest.fixture(scope="module")
def scanned_multi_1d(data_bkg_1d):
    data, bkg = data_bkg_1d
    hunter = BH.BumpHunter1D(**PARAMS_1D)
    hunter.bump_scan([data, data], [bkg, bkg], multi_chan=True)
    return hunter


@pytest.fixture(scope="module")
def scanned_multi_2d(data_bkg_2d):
    data, bkg = data_bkg_2d
    hunter = BH.BumpHunter2D(**PARAMS_2D)
    hunter.bump_scan([data, data], [bkg, bkg], multi_chan=True)
    return hunter


@pytest.fixture(scope="module")
def scanned_single_2d(data_bkg_2d):
    data, bkg = data_bkg_2d
    hunter = BH.BumpHunter2D(**PARAMS_2D)
    hunter.bump_scan(data, bkg)
    return hunter


def test_multi_chan_1d_scans_every_channel(scanned_multi_1d):
    assert np.asarray(scanned_multi_1d.res_ar).ndim == 2
    assert len(scanned_multi_1d.min_loc_ar[0]) == 2
    assert len(scanned_multi_1d.min_width_ar[0]) == 2


def test_multi_chan_1d_finds_the_known_bump(scanned_multi_1d):
    assert list(scanned_multi_1d.min_loc_ar[0]) == [EXPECTED_LOC] * 2
    assert list(scanned_multi_1d.min_width_ar[0]) == [EXPECTED_WIDTH] * 2


def test_multi_chan_1d_fills_pseudo_results(scanned_multi_1d, data_bkg_1d):
    assert len(scanned_multi_1d.min_Pval_ar) == PARAMS_1D["npe"] + 1
    assert len(scanned_multi_1d.t_ar) == PARAMS_1D["npe"] + 1

    # t is summed over the channels, so two identical channels double it
    single = BH.BumpHunter1D(**PARAMS_1D)
    single.bump_scan(*data_bkg_1d)
    assert scanned_multi_1d.t_ar[0] == pytest.approx(2 * single.t_ar[0])


def test_multi_chan_1d_plot_tomography_per_channel(
    scanned_multi_1d, data_bkg_1d, tmp_path
):
    data, _ = data_bkg_1d
    for chan in (0, 1):
        out = tmp_path / f"tomography_chan{chan}.png"
        scanned_multi_1d.plot_tomography([data, data], filename=str(out), chan=chan)
        assert out.exists() and out.stat().st_size > 0


def test_multi_chan_2d_scans_every_channel(scanned_multi_2d, scanned_single_2d):
    assert np.asarray(scanned_multi_2d.res_ar).ndim == 2
    assert len(scanned_multi_2d.min_loc_ar[0]) == 2

    # t is summed over the channels, so two identical channels double it
    assert scanned_multi_2d.t_ar[0] == pytest.approx(2 * scanned_single_2d.t_ar[0])


def _scan_summary(hunter):
    return (
        hunter.global_Pval,
        float(hunter.significance),
        int(hunter.min_loc_ar[0]),
        int(hunter.min_width_ar[0]),
        float(hunter.min_Pval_ar[0]),
        float(hunter.signal_eval),
        hunter.norm_scale,
    )


def test_result_is_independent_of_nworker(data_bkg_1d):
    data, bkg = data_bkg_1d
    serial = BH.BumpHunter1D(**PARAMS_1D)
    serial.bump_scan(data, bkg)
    threaded = BH.BumpHunter1D(**{**PARAMS_1D, "nworker": 4})
    threaded.bump_scan(data, bkg)
    assert _scan_summary(threaded) == _scan_summary(serial)


def test_result_is_independent_of_is_hist(data_bkg_1d):
    data, bkg = data_bkg_1d
    raw = BH.BumpHunter1D(**PARAMS_1D)
    raw.bump_scan(data, bkg)
    binned = BH.BumpHunter1D(**PARAMS_1D)
    binned.bump_scan(
        np.histogram(data, bins=60, range=PARAMS_1D["rang"])[0],
        np.histogram(bkg, bins=60, range=PARAMS_1D["rang"])[0],
        is_hist=True,
    )
    assert _scan_summary(binned) == _scan_summary(raw)


def test_scan_twice_is_reproducible(data_bkg_1d):
    data, bkg = data_bkg_1d
    first = BH.BumpHunter1D(**PARAMS_1D)
    first.bump_scan(data, bkg)
    second = BH.BumpHunter1D(**PARAMS_1D)
    second.bump_scan(data, bkg)
    assert _scan_summary(second) == _scan_summary(first)


def test_deficit_mode_runs(data_bkg_1d):
    data, bkg = data_bkg_1d
    hunter = BH.BumpHunter1D(**{**PARAMS_1D, "mode": "deficit"})
    hunter.bump_scan(data, bkg)

    # A deficit holds fewer events than the reference, and is not the known excess
    assert hunter.signal_eval < 0
    assert int(hunter.min_loc_ar[0]) != EXPECTED_LOC


def test_scan_without_pseudo_data_keeps_previous_stats(data_bkg_1d):
    data, bkg = data_bkg_1d
    hunter = BH.BumpHunter1D(**PARAMS_1D)
    hunter.bump_scan(data, bkg)
    global_Pval, significance = hunter.global_Pval, hunter.significance

    hunter.bump_scan(data, bkg, do_pseudo=False)

    # The test statistics of the first scan must be reused, not recomputed
    assert len(hunter.t_ar) == PARAMS_1D["npe"] + 1
    assert hunter.global_Pval == global_Pval
    assert hunter.significance == significance
    assert int(hunter.min_loc_ar[0]) == EXPECTED_LOC
