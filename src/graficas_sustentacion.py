"""
Figuras para la presentacion de sustentacion (formato apaisado, letra grande).
Solo lee caches de OGLE; no recalcula periodogramas.

  1. sust_skew_ogle.png: distribucion acumulada del coeficiente de asimetria
     corregido en OGLE (3000 binarias, 1500 Cefeidas, 1500 RR Lyrae), con el
     umbral de decision.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from robustez_sinteticas import CACHE_SKEW_OGLE, UMBRAL_SKEW

OUT = Path(__file__).resolve().parent.parent / "Presentacion_Sustentacion" / "img"
VERDE, AGUA, NARANJA = "#5e7e3e", "#4596a4", "#eb6834"
TINTA, REJILLA = "#4a4a45", "#e4e3df"
X_MIN = -3.0

plt.rcParams.update({"font.family": "Franklin Gothic Book", "font.size": 18, "axes.edgecolor": TINTA,
                     "xtick.color": TINTA, "ytick.color": TINTA, "axes.labelcolor": "#141412"})


def ecdf(ax, valores, color, etiqueta, estilo):
    v = np.sort(np.where(np.isnan(valores), X_MIN, valores))
    y = np.arange(1, v.size + 1) / v.size
    ax.step(v, y, where="post", color=color, linewidth=3, linestyle=estilo, label=etiqueta)


def figura_skew():
    ogle = pd.read_csv(CACHE_SKEW_OGLE)
    fig, ax = plt.subplots(figsize=(10, 5.6))
    for clase, color, etiqueta, estilo in [("Binaria", VERDE, "Binarias (3000)", "-"),
                                           ("Cefeida", NARANJA, "Cefeidas (1500)", "--"),
                                           ("RR Lyrae", AGUA, "RR Lyrae (1500)", ":")]:
        ecdf(ax, ogle.loc[ogle["clase"] == clase, "skew_corregida"].to_numpy(), color, etiqueta, estilo)
    ax.axvline(UMBRAL_SKEW, color=TINTA, linewidth=1.5)
    ax.annotate(rf"$\gamma_\star={UMBRAL_SKEW}$", (UMBRAL_SKEW, 0.04), xytext=(8, 0),
                textcoords="offset points", color=TINTA, fontsize=20)
    ax.set_xscale("symlog", linthresh=1.0)
    ax.set_xlim(X_MIN, 1e3)
    ax.set_xticks([-1, 0, 1, 10, 100, 1000], ["−1", "0", "1", "10", "100", "1000"])
    ax.minorticks_off()
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("Coeficiente de asimetría corregido")
    ax.set_ylabel("Fracción acumulada")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color=REJILLA, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "sust_skew_ogle.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    figura_skew()
