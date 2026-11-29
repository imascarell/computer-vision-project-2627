# diagnostico_vivo.py - Como clasifica el modelo CADA letra en directo (Fase 6)
#
# Usa exactamente el mismo reconocimiento que demo.py (demo.frame_label + data/modelo.npz),
# pero sin decoder: solo cuenta que etiqueta da el clasificador frame a frame.
#
# Uso:  python diagnostico_vivo.py
#   1) quita la mano de la ROI y pulsa b       -> fondo de referencia
#   2) palma sobre el cuadrado cian y pulsa p  -> color de tu piel
#   3) pulsa 1 C | 2 U | 3 B | 4 I | 5 L, haz ESE signo con la mano quieta dentro de la ROI
#      y mantenlo CAPTURE_SECONDS segundos (sale "REC"); al terminar imprime el resumen
#   q  salir (imprime la tabla final)
#
# Guarda captures/diag_<letra>.png con las mascaras mal clasificadas o rechazadas de esa letra.

import os
import time
import cv2
import numpy as np

import segmentation as seg
from cam import open_camera, driver_state
from camera import load_maps
from classifier import Classifier
from demo import frame_label

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(HERE, "data", "modelo.npz")
CAPTURE_DIR = os.path.join(HERE, "captures")
LETTERS = ["C", "U", "B", "I", "L"]
LETTER_KEYS = {ord("1"): "C", ord("2"): "U", ord("3"): "B", ord("4"): "I", ord("5"): "L"}
CAPTURE_SECONDS = 4.0
MAX_SAVED = 24                      # mascaras malas que se guardan por letra


def summarize(letter, labels, dists):
    """Texto con el reparto de etiquetas de una captura. labels: None = sin mano."""
    with_hand = [(l, d) for l, d in zip(labels, dists) if l is not None]
    n_all = len(labels)
    n = len(with_hand)
    if n == 0:
        return "%s: ningun frame con mano (de %d)" % (letter, n_all)
    parts = []
    for name in LETTERS + ["?"]:
        k = sum(1 for l, _ in with_hand if l == name)
        if k:
            parts.append("%s %d%%" % (name, round(100.0 * k / n)))
    med = float(np.median([d for _, d in with_hand]))
    return "%s: %d frames con mano (de %d) | %s | distancia mediana %.3f" % (
        letter, n, n_all, " ".join(parts), med)


def save_bad(letter, masks):
    if not masks:
        return None
    os.makedirs(CAPTURE_DIR, exist_ok=True)
    side, cols = seg.OUT, 12
    masks = masks[:MAX_SAVED]
    rows = (len(masks) + cols - 1) // cols
    canvas = np.zeros((rows * side, cols * side), np.uint8)
    for i, m in enumerate(masks):
        canvas[(i // cols) * side:(i // cols + 1) * side, (i % cols) * side:(i % cols + 1) * side] = m
    path = os.path.join(CAPTURE_DIR, "diag_%s.png" % letter)
    cv2.imwrite(path, canvas)
    return path


def main():
    clf = Classifier.load(MODEL_FILE)
    size, map1, map2 = load_maps()
    cap = open_camera()
    if not cap.isOpened():
        print("No se pudo abrir la camara")
        return
    print("Driver:", driver_state(cap))
    print("Modelo: %s k=%d | tau = %.3f" % (clf.feats, clf.k, clf.tau))

    roi = list(seg.ROI)
    bg = None
    bg_chroma = None
    skin_center = None
    skin_std = None
    collecting = None
    bg_frames = []
    skin_frames = []

    rec_letter = None            # letra que se esta capturando
    rec_start = 0.0
    labels, dists, bad_masks = [], [], []
    summaries = {}

    cv2.namedWindow("diagnostico")
    cv2.moveWindow("diagnostico", 0, 0)
    cv2.namedWindow("mascara")
    cv2.moveWindow("mascara", 660, 0)

    while True:
        ok, frame = cap.read()
        if not ok:
            print("No se pudo leer un frame")
            break
        frame = cv2.remap(frame, map1, map2, cv2.INTER_LINEAR)
        roi_img = seg.get_roi(frame, roi)

        if collecting == "bg":
            bg_frames.append(roi_img.astype(np.float32))
            if len(bg_frames) == seg.N_BG:
                bg = cv2.GaussianBlur(np.mean(bg_frames, axis=0).astype(np.uint8), (5, 5), 0)
                bg_chroma = seg.chroma_of(bg)
                collecting = None
                print("Fondo capturado: Cr = %.1f | Cb = %.1f" % (bg_chroma[0], bg_chroma[1]))
        elif collecting == "skin":
            skin_frames.append(seg.skin_samples(roi_img))
            if len(skin_frames) == seg.N_SKIN:
                data = np.vstack(skin_frames)
                skin_center = data.mean(axis=0)
                skin_std = data.std(axis=0)
                collecting = None
                print("Piel: Cr = %.1f (std %.1f) | Cb = %.1f (std %.1f)"
                      % (skin_center[0], skin_std[0], skin_center[1], skin_std[1]))

        ready = bg is not None and skin_center is not None and collecting is None
        label, dist, pasos = None, 0.0, None
        if ready:
            lo, hi = seg.skin_range(skin_center, skin_std, seg.MIN_HALF)
            label, dist, pasos = frame_label(roi_img, bg, lo, hi, clf)

        # captura de la letra elegida
        if rec_letter is not None:
            labels.append(label)
            dists.append(dist)
            if label is not None and label != rec_letter and pasos is not None:
                bad_masks.append(pasos["mascara64"].copy())
            if time.time() - rec_start >= CAPTURE_SECONDS:
                text = summarize(rec_letter, labels, dists)
                summaries[rec_letter] = text
                print(text)
                path = save_bad(rec_letter, bad_masks)
                if path:
                    print("   mascaras mal clasificadas o rechazadas: %s" % path)
                rec_letter = None

        # pantalla
        view = frame.copy()
        x, y, w, h = roi
        cv2.rectangle(view, (x, y), (x + w, y + h), (0, 220, 255), 2)
        if collecting == "bg":
            hint = "Capturando fondo (%d/%d): no muevas nada" % (len(bg_frames), seg.N_BG)
        elif collecting == "skin":
            hint = "Capturando piel (%d/%d): palma quieta" % (len(skin_frames), seg.N_SKIN)
        elif bg is None:
            hint = "PASO 1: quita la mano de la ROI y pulsa b"
        elif skin_center is None:
            hint = "PASO 2: palma sobre el cuadrado cian y pulsa p"
            sx, sy, sw, sh = seg.sample_box(w, h)
            cv2.rectangle(view, (x + sx, y + sy), (x + sx + sw, y + sy + sh), (255, 255, 0), 1)
        elif rec_letter is not None:
            hint = "REC %s: manten el signo (%.1f s)" % (
                rec_letter, max(0.0, CAPTURE_SECONDS - (time.time() - rec_start)))
        else:
            hint = "Pulsa 1 C | 2 U | 3 B | 4 I | 5 L y haz ese signo"
        seg.put(view, hint, 25, (0, 220, 255), 0.55)
        if ready:
            shown = "sin mano" if label is None else "%s  (dist %.3f, tau %.3f)" % (label, dist, clf.tau)
            seg.put(view, shown, 55, (0, 255, 0), 0.7)
        cv2.imshow("diagnostico", view)
        small = np.zeros((seg.OUT, seg.OUT), np.uint8) if pasos is None else pasos["mascara64"]
        cv2.imshow("mascara", cv2.resize(small, (256, 256), interpolation=cv2.INTER_NEAREST))

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("b") and rec_letter is None:
            bg_frames = []
            collecting = "bg"
        elif key == ord("p") and rec_letter is None:
            skin_frames = []
            collecting = "skin"
        elif key in LETTER_KEYS and ready and rec_letter is None:
            rec_letter = LETTER_KEYS[key]
            rec_start = time.time()
            labels, dists, bad_masks = [], [], []

    cap.release()
    cv2.destroyAllWindows()
    if summaries:
        print("\n== Resumen ==")
        for letter in LETTERS:
            if letter in summaries:
                print(summaries[letter])


if __name__ == "__main__":
    main()
