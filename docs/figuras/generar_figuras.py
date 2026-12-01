# generar_figuras.py - Genera las figuras de la fase 7 en docs/figuras/
#
# Uso (desde cualquier carpeta):  python docs/figuras/generar_figuras.py
# Necesita matplotlib ademas de los requisitos del proyecto.
#   - diagrama_bloques.png            : pipeline completo
#   - secuencia_transformaciones.png  : los 7 pasos de la segmentacion (letra C)
#   - letras_roi_mascara.png          : las 5 letras (ROI y mascara 64x64) + el puno A (solo mascara)
#   - diagrama_estados.png            : maquina de estados del decodificador (dos niveles)
#   - matriz_confusion.png            : evaluacion offline anidada (un bloque fuera), 6 clases
# Las imagenes salen de security/captures/ (la mascara del puno y la matriz, de security/data/dataset.npz);
# no se escribe nada fuera de docs/figuras/.

import os
import sys
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
SEC = os.path.abspath(os.path.join(HERE, "..", "..", "security"))
CAP = os.path.join(SEC, "captures")
sys.path.insert(0, SEC)

# captura seg_NN -> letra (comprobado mirando las imagenes de la ROI)
LETRA_CAPTURA = {"C": 1, "I": 4, "L": 5, "B": 6, "U": 7}
ORDEN = ["C", "U", "B", "I", "L"]
ORDEN6 = ORDEN + ["A"]                     # A = puno (borra el ultimo signo)


def caja(ax, x, y, w, h, texto, color="#dbe9f6", borde="#2b5d8a", fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=color, ec=borde, lw=1.5))
    ax.text(x + w / 2, y + h / 2, texto, ha="center", va="center", fontsize=fs)


def flecha(ax, p, q, texto=None, rad=0.0, fs=8, off=(0, 0.12), color="#333333"):
    ax.annotate("", xy=q, xytext=p,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4,
                                connectionstyle="arc3,rad=%.2f" % rad))
    if texto:
        ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], texto,
                ha="center", va="center", fontsize=fs, color=color)


def camino(ax, pts, color="#333333"):
    """Linea quebrada con punta de flecha en el ultimo tramo."""
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    ax.plot(xs[:-1], ys[:-1], color=color, lw=1.4, solid_capstyle="butt")
    ax.annotate("", xy=pts[-1], xytext=pts[-2],
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4, shrinkA=0, shrinkB=0))


# ------------------------------------------------------------------ 1. bloques
def fig_bloques():
    fig, ax = plt.subplots(figsize=(13, 4.4))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 4.4)
    ax.axis("off")
    fila1 = ["Camara\n640x480", "Undistort\n(remap con\ncalib.npz)", "ROI\n240x240", "YCrCb",
             "Piel (Cr,Cb)\nAND\nresta de fondo", "Morfologia\n+ contorno mayor"]
    fila2 = ["Mascara\n64x64", "Features\nHu, geometria,\nHOG", "k-NN (k=3)\ncon rechazo tau",
             "Decodificador\n(maquina de\nestados)", "ACCESO CONCEDIDO\nDENEGADO\nBLOQUEADO"]
    w, h = 1.7, 1.2
    xs1 = [0.2 + i * 2.1 for i in range(len(fila1))]
    for x, t in zip(xs1, fila1):
        caja(ax, x, 2.9, w, h, t)
    for a, b in zip(xs1[:-1], xs1[1:]):
        flecha(ax, (a + w, 3.5), (b, 3.5))
    xs2 = [0.2 + i * 2.5 for i in range(len(fila2))]
    for i, (x, t) in enumerate(zip(xs2, fila2)):
        col = "#d8f0d8" if i == len(fila2) - 1 else "#dbe9f6"
        caja(ax, x, 0.5, 2.0, h, t, color=col, borde="#2b7a3a" if i == len(fila2) - 1 else "#2b5d8a")
    for a, b in zip(xs2[:-1], xs2[1:]):
        flecha(ax, (a + 2.0, 1.1), (b, 1.1))
    # de la fila 1 a la fila 2
    camino(ax, [(xs1[-1] + w / 2, 2.9), (xs1[-1] + w / 2, 2.45), (xs2[0] + 1.0, 2.45), (xs2[0] + 1.0, 1.7)])
    ax.text(6.5, 0.15, "etiqueta por frame que recibe el decodificador: C, U, B, I, L, \"?\" (mano desconocida) o None (sin mano)",
            ha="center", fontsize=8, color="#555555")
    ax.set_title("Sistema de seguridad: pipeline completo", fontsize=11)
    fig.savefig(os.path.join(HERE, "diagrama_bloques.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------- 2. secuencia de pasos
PASOS = [("01_roi", "1. ROI"), ("02_piel", "2. Piel (Cr,Cb)"), ("03_resta", "3. Resta de fondo"),
         ("04_and", "4. AND"), ("05_morfologia", "5. Morfologia"),
         ("06_contorno", "6. Contorno mayor"), ("07_mascara64", "7. Mascara 64x64")]


def leer(n, paso):
    im = cv2.imread(os.path.join(CAP, "seg_%02d_%s.png" % (n, paso)), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise SystemExit("Falta la captura seg_%02d_%s.png" % (n, paso))
    if im.ndim == 3:
        return cv2.cvtColor(im, cv2.COLOR_BGR2RGB), None
    return im, "gray"


def fig_secuencia():
    n = LETRA_CAPTURA["C"]
    fig, axs = plt.subplots(1, len(PASOS), figsize=(16, 2.9))
    for ax, (paso, titulo) in zip(axs, PASOS):
        im, cmap = leer(n, paso)
        ax.imshow(im, cmap=cmap, vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(titulo, fontsize=9)
        ax.axis("off")
    fig.suptitle("Secuencia de transformaciones (letra C, captura de la fase 2)", fontsize=11)
    fig.savefig(os.path.join(HERE, "secuencia_transformaciones.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def mascara_puno():
    """Mascara 64x64 del puno A mas cercana a la media de su clase (no hay captura de la ROI del puno)."""
    d = np.load(os.path.join(SEC, "data", "dataset.npz"))
    m = d["masks"][d["labels"] == "A"].astype(np.float32)
    return m[np.argmin(((m - m.mean(axis=0)) ** 2).sum(axis=(1, 2)))].astype(np.uint8)


def fig_letras():
    fig, axs = plt.subplots(2, 6, figsize=(13, 4.6))
    for j, letra in enumerate(ORDEN):
        n = LETRA_CAPTURA[letra]
        im, _ = leer(n, "01_roi")
        axs[0, j].imshow(im)
        axs[0, j].set_title(letra, fontsize=12)
        m, _ = leer(n, "07_mascara64")
        axs[1, j].imshow(m, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    # puno A: solo mascara (del dataset); no hay captura de su ROI
    axs[0, 5].set_title("A (puno)", fontsize=12)
    axs[0, 5].text(0.5, 0.5, "sin captura\nde la ROI", ha="center", va="center", fontsize=9,
                   color="#666666", transform=axs[0, 5].transAxes)
    axs[1, 5].imshow(mascara_puno(), cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    for k in range(2):
        for j in range(6):
            axs[k, j].axis("off")
    axs[0, 0].text(-0.05, 0.5, "ROI", transform=axs[0, 0].transAxes, rotation=90, ha="right", va="center")
    axs[1, 0].text(-0.05, 0.5, "mascara 64x64", transform=axs[1, 0].transAxes, rotation=90,
                   ha="right", va="center")
    fig.suptitle("Los 5 signos de la clave CUBIL (capturas de la fase 2) y el puno A, que borra "
                 "(mascara del dataset)", fontsize=11)
    fig.savefig(os.path.join(HERE, "letras_roi_mascara.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ 3. estados
def fig_estados():
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 9.4), gridspec_kw={"height_ratios": [1.3, 1]})

    # --- nivel clave
    a1.set_xlim(0, 12)
    a1.set_ylim(0, 6.4)
    a1.axis("off")
    a1.set_title("Nivel clave", fontsize=11, loc="left")
    caja(a1, 4.6, 2.6, 2.6, 1.2, "INPUT\n(se leen signos)", color="#fff2cc", borde="#b38600", fs=10)
    caja(a1, 9.0, 4.6, 2.6, 1.0, "GRANTED\nACCESO CONCEDIDO", color="#d8f0d8", borde="#2b7a3a")
    caja(a1, 9.0, 0.7, 2.6, 1.0, "DENIED\n(2 s en pantalla)", color="#fde0dc", borde="#b3261e")
    caja(a1, 0.4, 0.7, 2.6, 1.0, "LOCKED\n(30 s sin leer signos)", color="#f4cccc", borde="#990000")
    flecha(a1, (7.2, 3.6), (9.0, 4.9))
    a1.text(7.4, 5.3, "5 signos confirmados,\ntodos coinciden", ha="center", fontsize=8)
    flecha(a1, (7.2, 2.8), (9.0, 1.7))
    a1.text(10.4, 2.6, "5 signos confirmados,\nalguno no coincide\n(fallos < 3)", ha="center", fontsize=8)
    flecha(a1, (9.0, 1.1), (6.6, 2.6))
    a1.text(7.2, 0.9, "tras 2 s: se borra\nla secuencia", ha="center", fontsize=8)
    flecha(a1, (4.6, 2.8), (3.0, 1.7))
    a1.text(2.0, 3.2, "5 signos confirmados, alguno mal\ny es el 3.er fallo seguido", ha="center", fontsize=8)
    flecha(a1, (3.0, 1.0), (5.2, 2.6))
    a1.text(4.4, 0.55, "tras 30 s: fallos = 0\ny se borra la secuencia", ha="center", fontsize=8)
    # timeout (bucle sobre INPUT)
    a1.annotate("", xy=(5.4, 3.8), xytext=(6.4, 3.8),
                arrowprops=dict(arrowstyle="-|>", lw=1.4, color="#333333", connectionstyle="arc3,rad=1.6"))
    a1.text(3.4, 5.0, "TIMEOUT: 5 s sin confirmar un signo\n-> se borra lo introducido (no cuenta como fallo)\nTecla r: lo mismo (no durante LOCKED)",
            ha="center", fontsize=8)
    a1.text(9.0, 4.1, "GRANTED pone fallos = 0 y no vuelve\na INPUT por si solo", fontsize=7.5, color="#2b7a3a")

    # --- nivel signo
    a2.set_xlim(0, 12)
    a2.set_ylim(-0.4, 5)
    a2.axis("off")
    a2.set_title("Nivel signo (dentro de INPUT)", fontsize=11, loc="left")
    caja(a2, 0.4, 2.2, 2.6, 1.2, "WAIT_HAND", color="#e8e8e8", borde="#666666", fs=10)
    caja(a2, 4.7, 2.2, 2.6, 1.2, "DETECTING", color="#fff2cc", borde="#b38600", fs=10)
    caja(a2, 9.0, 2.2, 2.6, 1.2, "WAIT_NEUTRAL", color="#d8f0d8", borde="#2b7a3a", fs=10)
    flecha(a2, (3.0, 2.8), (4.7, 2.8))
    a2.text(3.85, 3.5, "aparece mano\n(etiqueta != None)", ha="center", fontsize=8)
    flecha(a2, (7.3, 2.8), (9.0, 2.8))
    a2.text(8.15, 3.7, "signo en >= 80 % de los\nultimos 15 frames (y no es \"?\")\n-> signo confirmado", ha="center", fontsize=8)
    camino(a2, [(10.3, 2.2), (10.3, 0.7), (1.7, 0.7), (1.7, 2.2)])
    a2.text(6.0, 0.4, "10 frames seguidos sin mano (se retira la mano)", ha="center", fontsize=8)
    camino(a2, [(5.4, 2.2), (5.4, 1.5), (2.4, 1.5), (2.4, 2.2)])
    a2.text(3.9, 1.1, "10 frames sin mano sin confirmar", ha="center", fontsize=8)
    a2.text(6.0, 4.6, "Cada signo confirmado se anade a la secuencia, coincida o no con la clave (solo se anota un error interno)",
            ha="center", fontsize=8, color="#555555")

    fig.savefig(os.path.join(HERE, "diagrama_estados.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------- 4. matriz de confusion
def fig_matriz():
    import eval_clasificador as ev
    d = np.load(os.path.join(SEC, "data", "dataset.npz"))
    y, bloque = d["labels"], d["bloque"]
    todos = np.arange(len(y))
    pred = np.empty(len(y), dtype="<U1")
    for t in np.unique(bloque):
        train, test = todos[bloque != t], todos[bloque == t]
        cfg, _ = ev.elegir(d, train)
        c = ev.ajustar(d, train, cfg)
        pred[test] = ev.predecir(c, d, test)[0]
    n = len(ORDEN6)
    cm = np.zeros((n, n), int)
    for real, pr in zip(y, pred):
        cm[ORDEN6.index(real), ORDEN6.index(pr)] += 1
    print("matriz de confusion:\n", cm, " aciertos %d/%d" % (np.trace(cm), cm.sum()))
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.sum(axis=1).max())
    for i in range(n):
        for j in range(n):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > 20 else "black", fontsize=11)
    ax.set_xticks(range(n))
    ax.set_xticklabels(ORDEN6)
    ax.set_yticks(range(n))
    ax.set_yticklabels(ORDEN6)
    ax.set_xlabel("letra predicha")
    ax.set_ylabel("letra real")
    ax.set_title("Matriz de confusion, 6 clases (un bloque fuera, sin rechazo)\n%d/%d aciertos, una sola sesion: optimista"
                 % (np.trace(cm), cm.sum()), fontsize=9)
    fig.savefig(os.path.join(HERE, "matriz_confusion.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_bloques()
    fig_secuencia()
    fig_letras()
    fig_estados()
    fig_matriz()
    print("Figuras guardadas en " + HERE)
