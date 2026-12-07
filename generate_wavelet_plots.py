"""Plot Daubechies db4/db8 scaling and wavelet functions for the thesis DWT appendix.

Run with: python generate_wavelet_plots.py   (writes figures/wavelet_db4.png and figures/wavelet_db8.png)
"""
import matplotlib.pyplot as plt
import pywt

from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent / "figures"
OUT_DIR.mkdir(exist_ok=True)

BG = "#fcfcfb"
SCALING_COLOR = "#2a78d6"
WAVELET_COLOR = "#c0392b"


def plot_family(name, out_path):
    wavelet = pywt.Wavelet(name)
    phi, psi, x = wavelet.wavefun(level=8)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), facecolor=BG)
    for ax in axes:
        ax.set_facecolor(BG)
        ax.axhline(0, color="#999999", linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].plot(x, phi, color=SCALING_COLOR, linewidth=1.6)
    axes[0].set_title(f"{name.upper()} scaling function $\\phi(t)$")

    axes[1].plot(x, psi, color=WAVELET_COLOR, linewidth=1.6)
    axes[1].set_title(f"{name.upper()} wavelet function $\\psi(t)$")

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    plot_family("db4", f"{OUT_DIR}/wavelet_db4.png")
    plot_family("db8", f"{OUT_DIR}/wavelet_db8.png")


if __name__ == "__main__":
    main()
