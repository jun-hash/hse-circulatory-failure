"""모든 Task 그림의 공통 스타일. 발표용 그림의 제목·축·범례는 영어 (CLAUDE.md).

색: 검증된 categorical 팔레트(고정 순서, 순환 금지), 크기는 단일 hue sequential,
극성은 blue–gray–red diverging. 축과 grid는 옅게, 선은 2px.
import하면 matplotlib을 Agg backend + 위 스타일로 설정한다.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1", "#ffffff"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#eef4fc", "#9cc0ef", "#2a78d6", "#123f78"])
DIV = LinearSegmentedColormap.from_list("div_bgr", ["#2a78d6", "#f2f1ee", "#e34948"])
MODEL_COLORS = {"logistic": SERIES[0], "lightgbm": SERIES[1], "lstm": SERIES[2], "grud": SERIES[6],
                "transformer": SERIES[4], "baseline": MUTED}
MODEL_NAMES = {"logistic": "Logistic regression", "lightgbm": "LightGBM", "lstm": "LSTM",
               "grud": "GRU-D", "transformer": "Transformer"}


def apply_style() -> None:
    """matplotlib rcParams에 프로젝트 공통 스타일을 적용한다."""
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 220, "savefig.bbox": "tight", "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE, "axes.edgecolor": MUTED, "axes.linewidth": 0.8, "axes.labelcolor": INK2,
        "axes.titlesize": 12.5, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
        "axes.labelsize": 10.5, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.prop_cycle": matplotlib.cycler(color=SERIES),
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
        "xtick.major.size": 0, "ytick.major.size": 0,
        "legend.frameon": False, "legend.fontsize": 9.5, "lines.linewidth": 2.0,
        "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 10.5,
    })


def save(fig: plt.Figure, path: Path | str) -> Path:
    """그림을 저장하고 닫는다. 상위 폴더는 자동 생성."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


apply_style()
