"""Plot functions draw what the package returns: right panels, season labels, real-time axes."""
import numpy as np
import pandas as pd
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import seasonprism as sprism  # noqa: E402

RNG = np.random.default_rng(3)


@pytest.fixture(scope="module")
def year():
    """10 years, three planted seasons (days 1-120, 121-240, 241-365) in two variables."""
    t = pd.date_range("2001-01-01", "2010-12-31", freq="D")
    doy = sprism.to_365_doy(t).to_numpy()
    level = np.select([doy <= 120, doy <= 240], [0.0, 3.0], 1.5)
    df = pd.DataFrame({"time": t, "a": level + RNG.normal(0, 0.5, len(t)),
                       "b": -level + RNG.normal(0, 0.5, len(t))}).dropna()
    prof, _ = sprism.climatology(df, ["a", "b"])
    return df, prof, sprism.discover(prof, ["a", "b"])


def _texts(fig):
    return [t.get_text() for ax in fig.axes for t in ax.texts]


def test_steps_and_seasons(year):
    df, prof, fit = year
    fig = sprism.plot_steps(df, prof, fit)
    assert len(fig.axes) == 8  # 2 variables x 4 steps
    fig = sprism.plot_seasons(prof, fit, names={fit["segments"][1]["cluster_id"]: "Wet"})
    assert len(fig.axes) == 2 and "Wet" in _texts(fig)
    fig.canvas.draw()
    assert [t.get_text() for t in fig.axes[-1].get_xticklabels()][:2] == ["Jan", "Feb"]
    plt.close("all")


def test_stripes_and_correlogram(year):
    _, _, fit = year
    fig = sprism.plot_stripes({"fit": fit, "labels": np.repeat([0, 1, 0], [100, 150, 115])})
    assert [t.get_text() for t in fig.axes[0].get_yticklabels()] == ["fit", "labels"]
    curve = pd.DataFrame({"radius_km": [25.0, 75, 125, 175], "mean": [0.9, 0.6, 0.35, 0.2]})
    fig = sprism.plot_correlogram({"temperature": curve}, threshold=0.4)
    assert "  temperature: 125 km" in _texts(fig)
    plt.close("all")


def test_cycle_axis_in_hours():
    t = pd.date_range("2024-01-01", periods=60 * 24, freq="h")
    df = pd.DataFrame({"x": np.sin(2 * np.pi * t.hour / 24) + RNG.normal(0, 0.1, len(t)),
                       "y": np.cos(2 * np.pi * t.hour / 24) + RNG.normal(0, 0.1, len(t))}, index=t)
    out, info = sprism.prepare_cycle(df, "x", period_days=1.0, fixed=True)
    prof, _ = sprism.climatology(out, ["x", "y"], min_valid_doys=info["min_valid_doys"])
    fit = sprism.discover(prof, ["x", "y"])
    fig = sprism.plot_seasons(prof, fit, boundaries=info["boundaries"])
    fig.canvas.draw()
    labels = [t.get_text() for t in fig.axes[-1].get_xticklabels()]
    assert labels and all(s.endswith(" h") for s in labels)
    plt.close("all")
