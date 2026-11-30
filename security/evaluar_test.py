# evaluar_test.py - Evalua un fichero de prueba (otro dia / luz) contra el modelo actual
#
# NO reentrena: carga data/modelo.npz tal cual y predice cada frame del fichero de prueba.
#   - "bien"      : aceptado y letra correcta
#   - "rechazado" : el modelo dice "?" (distancia media a los k vecinos > tau)
#   - "confundido": aceptado pero con otra letra (que es lo grave: puede dar un signo falso)
#
# Uso:  python evaluar_test.py test_dia2.npz            (busca en data/)
#       python evaluar_test.py test_dia2.npz --guardar  (ademas guarda results/prueba_<nombre>.csv)

import os
import sys
import numpy as np
from classifier import Classifier, UNKNOWN

HERE = os.path.dirname(os.path.abspath(__file__))
TODAS = ["C", "U", "B", "I", "L", "A"]      # A = puno (borrar); solo cuenta si esta en el modelo
BLOQUES = ["centrada", "antebrazo", "giro izq", "giro der"]
PCTS = [90, 95, 99]


def cargar(nombre):
    ruta = nombre if os.path.exists(nombre) else os.path.join(HERE, "data", nombre)
    if not os.path.exists(ruta):
        sys.exit("No existe %s" % ruta)
    return ruta, np.load(ruta)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        sys.exit("Uso: python evaluar_test.py test_dia2.npz [--guardar]")
    ruta, t = cargar(args[0])
    train = np.load(os.path.join(HERE, "data", "dataset.npz"))
    c = Classifier.load(os.path.join(HERE, "data", "modelo.npz"))

    # mismas condiciones de captura que el dataset
    if [int(v) for v in t["roi"]] != [int(v) for v in train["roi"]] or float(t["exposure"]) != float(train["exposure"]):
        print("AVISO: ROI o exposicion distintas del dataset (%s, %s vs %s, %s)"
              % (t["roi"], t["exposure"], train["roi"], train["exposure"]))

    y = np.array([str(v) for v in t["labels"]])
    # clases: las del modelo (el test no puede traer una letra que el modelo no conoce)
    LETRAS = [l for l in TODAS if l in set(c.y) or l in set(y)]
    falta = sorted(set(y) - set(str(v) for v in c.y))
    if falta:
        print("AVISO: el fichero tiene letras que el modelo NO conoce (%s): saldran como rechazadas o confundidas"
              % ", ".join(falta))
    bloque = t["bloque"]
    pred, dist = c.predict(t["hu"], t["geo"], t["hog"])               # con rechazo
    pred_sin, _ = c.predict(t["hu"], t["geo"], t["hog"], reject=False)  # letra mas votada

    # frames del test que son copia exacta de uno del entrenamiento (no deberia haber)
    copias = int(np.sum(np.any(np.all(t["masks"][:, None] == train["masks"][None], axis=(2, 3)), axis=1)))

    print("Fichero: %s | %d frames | modelo: %s k=%d | tau = %.3f (P%d)"
          % (ruta, len(y), c.feats, c.k, c.tau, c.pct))
    if copias:
        print("AVISO: %d frames son identicos a frames del entrenamiento" % copias)

    bien = (pred == y)
    rech = (pred == UNKNOWN)
    conf = ~bien & ~rech
    print("\n== 1. Por letra (frames) ==")
    print("   letra |  n | bien | rechazados | confundidos | distancia media (mediana)")
    for l in LETRAS:
        s = y == l
        if not s.any():
            print("   %-5s |  0 | sin datos" % l)
            continue
        print("   %-5s | %2d | %4d | %4d (%4.1f%%) | %4d (%4.1f%%) | %.3f (%.3f)"
              % (l, s.sum(), bien[s].sum(), rech[s].sum(), 100 * rech[s].mean(),
                 conf[s].sum(), 100 * conf[s].mean(), dist[s].mean(), np.median(dist[s])))
    print("   TOTAL | %2d | %4d | %4d (%4.1f%%) | %4d (%4.1f%%)"
          % (len(y), bien.sum(), rech.sum(), 100 * rech.mean(), conf.sum(), 100 * conf.mean()))

    print("\n== 2. Matriz de confusion (filas = real, columnas = predicha; ? = rechazado) ==")
    cols = LETRAS + [UNKNOWN]
    cm = np.zeros((len(LETRAS), len(cols)), int)
    for r, p in zip(y, pred):
        cm[LETRAS.index(r), cols.index(p)] += 1
    print("          " + " ".join("%4s" % x for x in cols))
    for i, l in enumerate(LETRAS):
        print("   %-5s  " % l + " ".join("%4d" % v for v in cm[i]))

    print("\n== 3. Por bloque (bien / rechazados / confundidos) ==")
    for b in np.unique(bloque):
        s = bloque == b
        print("   %-10s %3d frames: %3d / %3d / %3d" % (BLOQUES[int(b)], s.sum(), bien[s].sum(),
                                                         rech[s].sum(), conf[s].sum()))

    print("\n== 4. Tau: que pasaria con otro percentil (el modelo NO se cambia) ==")
    print("   percentil |   tau | rechazados | confundidos | bien")
    for p in PCTS:
        tau = np.percentile(c.intra, p)
        r = dist > tau
        b = ~r & (pred_sin == y)
        print("   P%-8d | %.3f | %9.1f%% | %10.1f%% | %4.1f%%"
              % (p, tau, 100 * r.mean(), 100 * np.mean(~r & (pred_sin != y)), 100 * b.mean()))

    # letras que mas se confunden (aceptadas con la letra equivocada)
    pares = {}
    for r, p in zip(y[conf], pred[conf]):
        pares[(r, p)] = pares.get((r, p), 0) + 1
    if pares:
        print("\n== 5. Confusiones aceptadas (real -> predicha) ==")
        for (r, p), n in sorted(pares.items(), key=lambda kv: -kv[1]):
            print("   %s -> %s: %d frames" % (r, p, n))

    if "--guardar" in sys.argv:
        carpeta = os.path.join(HERE, "results")
        os.makedirs(carpeta, exist_ok=True)
        nombre = os.path.splitext(os.path.basename(ruta))[0]
        salida = os.path.join(carpeta, "prueba_%s.csv" % nombre)
        np.savetxt(salida, cm, fmt="%d", delimiter=",", header=",".join(cols), comments="")
        print("\nGuardado: " + salida)


if __name__ == "__main__":
    main()
