# unir_puno.py - Une un fichero con el puno (A) a un dataset existente (sin camara)
#
# Comprueba que la ROI y la exposicion son iguales y que no hay mascaras repetidas, y escribe
# el resultado en OTRO fichero (nunca sobrescribe el de entrada). El fondo de la sesion no
# importa: el clasificador solo ve mascaras binarias.
#
# Uso:  python unir_puno.py dataset.npz dataset_puno.npz dataset_6clases.npz   (ficheros de data/)

import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PER_SAMPLE = ["masks", "labels", "hu", "geo", "hog", "bloque", "skin_lo", "skin_hi", "diff_thresh"]


def main():
    if len(sys.argv) != 4:
        sys.exit("Uso: python unir_puno.py base.npz puno.npz salida.npz (ficheros de data/)")
    base, puno = [np.load(os.path.join(HERE, "data", n)) for n in sys.argv[1:3]]
    out = os.path.join(HERE, "data", sys.argv[3])
    if os.path.exists(out):
        sys.exit("ERROR: %s ya existe; no se sobrescribe" % out)
    if [int(v) for v in base["roi"]] != [int(v) for v in puno["roi"]] or float(base["exposure"]) != float(puno["exposure"]):
        sys.exit("ERROR: ROI o exposicion distintas (%s %s vs %s %s)"
                 % (base["roi"], base["exposure"], puno["roi"], puno["exposure"]))
    repetidas = {m.tobytes() for m in base["masks"]}
    n_rep = sum(m.tobytes() in repetidas for m in puno["masks"])
    if n_rep:
        sys.exit("ERROR: %d mascaras del puno ya estan en el dataset base" % n_rep)
    if set(str(v) for v in base["labels"]) & set(str(v) for v in puno["labels"]):
        sys.exit("ERROR: alguna letra esta en los dos ficheros")
    data = {k: np.concatenate([base[k], puno[k]]) for k in PER_SAMPLE}
    data["roi"], data["exposure"] = base["roi"], base["exposure"]
    np.savez_compressed(out, **data)
    y = data["labels"]
    print("ROI %s | exposicion %.0f | sin mascaras repetidas" % (base["roi"], float(base["exposure"])))
    print("Guardado %s: %d muestras | " % (out, len(y)) +
          " ".join("%s %d" % (l, int(np.sum(y == l))) for l in ["C", "U", "B", "I", "L", "A"]))


if __name__ == "__main__":
    main()
