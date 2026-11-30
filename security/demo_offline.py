# demo_offline.py - Prueba de la Fase 5 SIN camara
#
# Alimenta la misma logica que demo.py (clasificador + decoder + teclas)
# con mascaras del dataset, y el bucle completo de demo.py con una camara simulada.
# Los datos son los de entrenamiento: esto valida la LOGICA, no la precision (eso es la Fase 6).
# Puno (A): si dataset.npz y modelo.npz ya lo incluyen, se usan; si no, se genera un puno
# SINTETICO y se entrena en memoria un modelo de 6 clases (no toca ningun fichero). Asi la logica
# del borrado se prueba aunque aun no se haya grabado el puno real.
#
# Uso:  python demo_offline.py

import os
import tempfile
import time
import cv2
import numpy as np

import decoder
import demo
import segmentation as seg
from classifier import Classifier
from features import DEFAULT_CAPTURES, extract

HERE = os.path.dirname(os.path.abspath(__file__))
FPS = 30
DT = 1 / FPS
DEFAULTS = (decoder.WINDOW, decoder.RATIO, decoder.NEUTRAL_FRAMES, decoder.TIMEOUT)

rng = np.random.RandomState(0)
data = np.load(os.path.join(HERE, "data", "dataset.npz"))
MASKS = {l: data["masks"][data["labels"] == l] for l in demo.LETTERS}
CIRCLE = np.zeros((64, 64), np.uint8)
cv2.circle(CIRCLE, (32, 32), 22, 255, -1)          # forma que el clasificador rechaza ("?")
clf = Classifier.load(demo.MODEL_FILE)
TAU0 = clf.tau
SYNTH_FIST = False


def synth_fist(n=40):
    """Puno sintetico: bola + antebrazo por abajo, con giros y tamanos distintos (solo pruebas)."""
    r = np.random.RandomState(1)
    out = []
    for i in range(n):
        m = np.zeros((64, 64), np.uint8)
        cx, cy = 32 + r.uniform(-2, 2), 24 + r.uniform(-2, 2)
        ax, ay = r.uniform(15, 19), r.uniform(12, 16)
        cv2.ellipse(m, (int(cx), int(cy)), (int(ax), int(ay)), r.uniform(-20, 20), 0, 360, 255, -1)
        w = r.uniform(8, 11)
        pts = np.array([[cx - w, cy + 5], [cx + w, cy + 5], [cx + w * .8, 64], [cx - w * .8, 64]], np.int32)
        cv2.fillPoly(m, [pts], 255)
        rot = cv2.getRotationMatrix2D((32, 32), r.uniform(-8, 8), 1.0)
        out.append((cv2.warpAffine(m, rot, (64, 64)) > 127).astype(np.uint8) * 255)
    return np.array(out)


if "A" not in set(str(v) for v in clf.y):
    SYNTH_FIST = True
    fists = synth_fist() if len(MASKS["A"]) == 0 else MASKS["A"]
    MASKS["A"] = fists
    feats = [extract(m) for m in fists]
    hu = np.vstack([data["hu"], np.array([f[0] for f in feats])])
    geo = np.vstack([data["geo"], np.array([f[1] for f in feats])])
    hog = np.vstack([data["hog"], np.array([f[2] for f in feats])])
    y = np.concatenate([data["labels"], np.array(["A"] * len(fists))])
    bl = np.concatenate([data["bloque"], np.arange(len(fists)) // 10 % 4])
    clf = Classifier(feats="hog", k=3, pct=95).fit(hu, geo, hog, y, bl)
    TAU0 = clf.tau
    print("(aviso) modelo.npz aun no tiene el puno: se usa un puno SINTETICO y un modelo en memoria")


def reset_params():
    decoder.WINDOW, decoder.RATIO, decoder.NEUTRAL_FRAMES, decoder.TIMEOUT = DEFAULTS
    clf.tau = TAU0


def new_session():
    reset_params()
    return demo.Session(clf)


def feed(sess, letters, t, hold=20, gap=12, noise=False, circle=False):
    """Simula hacer cada signo 'hold' frames (mascaras reales del dataset) y retirar la mano."""
    events = []
    for s in letters:
        for k in range(hold):
            if circle:
                mask = CIRCLE
            elif noise and k % 7 == 3:
                mask = CIRCLE                           # un frame mal clasificado
            else:
                mask = MASKS[s][rng.randint(len(MASKS[s]))]
            label, dist = demo.classify_mask(mask, clf)
            e = sess.process(label, t)
            t += DT
            if e:
                events.append(e)
        for k in range(gap):
            label, dist = demo.classify_mask(None, clf)
            e = sess.process(label, t)
            t += DT
            if e:
                events.append(e)
    return events, t


t = 0.0

# 1) clave correcta con ruido
s = new_session()
ev, t = feed(s, "CUBIL", t, noise=True)
print("1) CUBIL con ruido:", ev)
assert s.dec.key_state == "GRANTED"

# 2) secuencias incorrectas: todas se deniegan
bad = ["CUBLI", "LIBUC", "CUBIB", "UCBIL", "CCCCC", "BBBBB", "CUBIU"]
for _ in range(10):
    q = "".join(rng.choice(list("CUBIL"), 5))
    if q != "CUBIL":
        bad.append(q)
for q in bad:
    s = new_session()
    ev, t = feed(s, q, t)
    assert ev[-1] == "DENIED", (q, ev)
print("2) %d secuencias incorrectas: todas DENIED" % len(bad))

# 3) tres fallos seguidos -> LOCKED, r no desbloquea, a los 30 s vuelve
s = new_session()
for i in range(3):
    ev, t = feed(s, "LIBUC", t)
    t += decoder.DENIED_TIME + 0.1
    s.process(None, t)
assert s.dec.key_state == "LOCKED"
s.handle_key(ord("r"), t)
assert s.dec.key_state == "LOCKED"
t += decoder.LOCK_TIME + 1
s.process(None, t)
assert s.dec.key_state == "INPUT"
print("3) 3 fallos -> LOCKED; r no lo salta; tras 30 s -> INPUT")

# 4) mano no reconocida ("?") nunca confirma signos
s = new_session()
ev, t = feed(s, "???", t, circle=True)
assert len(s.dec.entered) == 0 and ev == []
print("4) forma no reconocida: 0 signos confirmados")

# 5) r tras GRANTED vuelve a pedir la clave
s = new_session()
ev, t = feed(s, "CUBIL", t)
assert s.dec.key_state == "GRANTED"
s.handle_key(ord("r"), t)
assert s.dec.key_state == "INPUT" and len(s.dec.entered) == 0
ev, t = feed(s, "CUBIL", t)
assert s.dec.key_state == "GRANTED"
print("5) r re-bloquea tras GRANTED y CUBIL vuelve a abrir")

# 6) timeout
s = new_session()
ev, t = feed(s, "CU", t)
t += decoder.TIMEOUT + 0.5
assert s.process(None, t) == "TIMEOUT" and len(s.dec.entered) == 0
print("6) timeout borra la secuencia")

# 7) CUBIL es la unica clave: ninguna tecla la cambia ni acepta otra
s = new_session()
for k in "nN\r\x1b":
    s.handle_key(ord(k), t)
assert decoder.KEY == list("CUBIL")
ev, t = feed(s, "LLUBC", t)
assert ev[-1] == "DENIED"
s = new_session()
ev, t = feed(s, "CUBIL", t)
assert ev[-1] == "GRANTED"
s.handle_key(ord("n"), t)                                # n no hace nada
assert s.dec.key_state == "GRANTED" and decoder.KEY == list("CUBIL")
print("7) la tecla n no cambia la clave; solo CUBIL concede")

# 8) ajuste de parametros en vivo (con limites)
s = new_session()
tau0 = TAU0
for k in "2" * 3 + "4" * 2 + "6" + "8" + "0":
    s.handle_key(ord(k), t)
assert decoder.WINDOW == 18 and decoder.RATIO == 0.9 and decoder.NEUTRAL_FRAMES == 11
assert decoder.TIMEOUT == 5.5 and clf.tau == round(tau0 + 0.02, 3)
for k in "1" * 100 + "3" * 100 + "5" * 100 + "7" * 100 + "9" * 100:
    s.handle_key(ord(k), t)
assert (decoder.WINDOW, decoder.RATIO, decoder.NEUTRAL_FRAMES, decoder.TIMEOUT, clf.tau) == (3, 0.5, 1, 1.0, 0.1)
print("8) teclas 1-0 ajustan N, ratio, M, timeout y tau, con limites")
reset_params()

# 9) velocidad de la parte sin camara (clasificador + decoder + overlay)
s = new_session()
frame = np.zeros((480, 640, 3), np.uint8)
n = 600
t0 = time.time()
for i in range(n):
    m = MASKS["CUBIL"[(i // 40) % 5]][i % 40]
    label, dist = demo.classify_mask(m if (i % 40) < 30 else None, clf)
    s.process(label, i * DT)
    demo.draw_view(frame, s, i * DT, 30.0, seg.ROI, label, dist, "")
dt = (time.time() - t0) / n
print("9) clasificador + decoder + overlay: %.2f ms/frame" % (dt * 1000))

# 10) pipeline real (segment -> features -> clasificador) sobre las capturas de la Fase 2
caps = []
for letter, num in DEFAULT_CAPTURES:
    img = cv2.imread(os.path.join(HERE, "captures", "seg_%02d_01_roi.png" % num))
    caps.append((letter, img))
lo, hi = data["skin_lo"][0], data["skin_hi"][0]
t_seg = []
res = []
for letter, img in caps:
    wall = np.median(img[:20, :20].reshape(-1, 3), axis=0).astype(np.uint8)
    bg = np.full_like(img, wall)                         # fondo liso aproximado (no hay ROI vacia guardada)
    t0 = time.time()
    label, dist, pasos = demo.frame_label(img, bg, lo, hi, clf)
    t_seg.append(time.time() - t0)
    res.append((letter, label, dist))
print("10) capturas reales de la Fase 2 -> etiqueta (esperada, obtenida, distancia):")
for letter, label, dist in res:
    print("      %s -> %s  d=%.3f" % (letter, label, dist))
print("    segment+features+clasificador: %.1f ms/frame (este entorno, orientativo)" % (1000 * np.mean(t_seg)))

# 11) bucle completo de demo.main() con camara simulada
reset_params()
_tmp = tempfile.mkdtemp()
demo.LOG_FILE = os.path.join(_tmp, "intentos.csv")
demo.FPS_FILE = os.path.join(_tmp, "fps.csv")
rois = {l: cv2.imread(os.path.join(HERE, "captures", "seg_%02d_01_roi.png" % n)) for l, n in DEFAULT_CAPTURES}
hands = {l: cv2.imread(os.path.join(HERE, "captures", "seg_%02d_05_morfologia.png" % n), 0) > 0
         for l, n in DEFAULT_CAPTURES}
wall = np.array([170, 110, 70], np.uint8)            # pared azulada: fuera del rango de piel
X, Y, W, H = seg.ROI


PALM = np.median(rois["B"][hands["B"]], axis=0).astype(np.uint8)    # color tipico de la mano


def palm_canvas():
    """Palma de la B y, en el cuadrado de calibracion, color de piel uniforme."""
    f = canvas("B")
    sx, sy, sw, sh = seg.sample_box(W, H)
    f[Y + sy:Y + sy + sh, X + sx:X + sx + sw] = PALM
    return f


def canvas(letter=None):
    """Pared lisa; con letra, se pegan encima solo los pixeles de la mano de esa captura."""
    f = np.full((480, 640, 3), wall, np.uint8)
    if letter is not None:
        roi = f[Y:Y + H, X:X + W]
        roi[hands[letter]] = rois[letter][hands[letter]]
    return f


class FakeCap:
    def __init__(self, schedule):
        self.frames = [f for f, k in schedule]
        self.keys = [k for f, k in schedule]
        self.i = 0

    def isOpened(self):
        return True

    def read(self):
        if self.i >= len(self.frames):
            return False, None
        self.i += 1
        return True, self.frames[self.i - 1]

    def get(self, p):
        return 0.0

    def set(self, p, v):
        return True

    def release(self):
        pass


def schedule_for(letters):
    sch = []
    sch += [(canvas(), None)] * 2 + [(canvas(), ord("b"))] + [(canvas(), None)] * (seg.N_BG + 2)
    sch += [(palm_canvas(), ord("p"))] + [(palm_canvas(), None)] * (seg.N_SKIN + 2)
    sch += [(canvas(), None)] * 15
    # tau sube con la tecla 0 (+0.02 cada vez) hasta ~1.0: las capturas de la Fase 2 sobre pared lisa
    # dan d de hasta ~0.8, y asi la prueba no depende del tau del modelo entrenado
    sch += [(canvas(), ord("0"))] * int(np.ceil((1.0 - TAU0) / 0.02))
    for s_ in letters:
        sch += [(canvas(s_), None)] * 20 + [(canvas(), None)] * 12
    sch += [(canvas(), ord("q"))]
    return sch


def run_fake(letters):
    cap = FakeCap(schedule_for(letters))
    box = []

    class S(demo.Session):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            box.append(self)

    demo.Session = S
    demo.open_camera = lambda: cap
    demo.driver_state = lambda c: "simulada"
    cv2.namedWindow = lambda *a: None
    cv2.moveWindow = lambda *a: None
    cv2.destroyAllWindows = lambda: None
    last = {}
    cv2.imshow = lambda name, img: last.__setitem__(name, img)
    cv2.waitKey = lambda ms: cap.keys[cap.i - 1] if cap.keys[cap.i - 1] else 255
    demo.main()
    return box[0], last


sess, last = run_fake("CUBIL")
print("11) bucle demo.main() con camara simulada, CUBIL:", sess.dec.key_state)
assert sess.dec.key_state == "GRANTED"
cv2.imwrite(os.path.join(tempfile.gettempdir(), "demo_granted.png"), last["demo"])
sess, last = run_fake("CUBLI")
print("    CUBLI:", sess.dec.key_state)
assert sess.dec.key_state == "DENIED"

# 12) registro de intentos y metricas (CSV temporal)
import subprocess
import sys
tmp = os.path.join(tempfile.mkdtemp(), "intentos.csv")
reset_params()
s = demo.Session(clf, tmp)
s.handle_key(ord("c"), t)
ev, t = feed(s, "CUBIL", t)                                   # correcta aceptada
s.handle_key(ord("r"), t)
ev, t = feed(s, "CUBLI", t)                                   # tipo correcta pero falla
t += decoder.DENIED_TIME + 0.1
s.process(None, t)
s.handle_key(ord("x"), t)
ev, t = feed(s, "LIBUC", t)                                   # incorrecta rechazada
t += decoder.DENIED_TIME + 0.1
s.process(None, t)
ev, t = feed(s, "CU", t)                                      # incorrecta: timeout
t += decoder.TIMEOUT + 0.5
s.process(None, t)
rows = open(tmp).read().strip().split("\n")
assert rows[0] == demo.LOG_HEADER and len(rows) == 5, rows
cols = [r.split(",") for r in rows[1:]]
assert [(c[1], c[2], c[4]) for c in cols] == [("correcta", "GRANTED", "CUBIL"),
    ("correcta", "DENIED", "CUBLI"), ("incorrecta", "DENIED", "LIBUC"), ("incorrecta", "TIMEOUT", "CU")], cols
assert abs(float(cols[0][3]) - 142 * DT) < 0.05               # 4 signos de 32 frames + 15 del ultimo = 142 frames
assert s.counts == {"correcta": 2, "incorrecta": 2}
out = subprocess.run([sys.executable, os.path.join(HERE, "metricas.py"), tmp], capture_output=True, text=True).stdout
assert "FRR = 1 / 2 = 50.0 %" in out and "FAR = 0 / 2 = 0.0 %" in out, out
print("12) registro de intentos y metricas OK (4 intentos: GRANTED, DENIED, DENIED, TIMEOUT)")
print(out)
reset_params()

# ------------------------------------------------------------------ puno = borrar (A)
# 13) el puno se reconoce como A y ninguna letra de la clave se confunde con el
reset_params()
lab_a = [demo.classify_mask(m, clf)[0] for m in MASKS["A"]]
assert all(l == "A" for l in lab_a), lab_a
bad_a = [(l, demo.classify_mask(m, clf)[0]) for l in "CUBIL" for m in MASKS[l]
         if demo.classify_mask(m, clf)[0] == "A"]
assert bad_a == [], bad_a
print("13) los %d punos se leen como A y ninguna de las 200 mascaras de CUBIL se lee como A%s"
      % (len(MASKS["A"]), " (puno SINTETICO)" if SYNTH_FIST else ""))

# 14) CUBIL con un borrado a mitad: GRANTED, se registra 1 borrado
tmp = os.path.join(tempfile.mkdtemp(), "intentos.csv")
s = demo.Session(clf, tmp)
s.handle_key(ord("c"), t)
ev, t = feed(s, "CUAUBIL", t)
assert ev.count("ERASE") == 1 and ev[-1] == "GRANTED", ev
assert s.dec.message == "ACCESO CONCEDIDO"
row = open(tmp).read().strip().split("\n")
assert row[0] == demo.LOG_HEADER and row[1].split(",")[2:6:1][0] == "GRANTED" and row[1].split(",")[-1] == "1", row
print("14) CUBIL con un puno a mitad: GRANTED y el CSV anota borrados = 1")

# 15) equivocarse y borrar: C U L -> puno -> B I L concede (el error se recalcula)
s = demo.Session(clf, tmp)
s.handle_key(ord("c"), t)
ev, t = feed(s, "CUL", t)
assert s.dec.error is True
ev, t = feed(s, "A", t)
assert ev == ["ERASE"] and s.dec.error is False and s.dec.message == "signo borrado"
frame = np.zeros((480, 640, 3), np.uint8)
demo.draw_view(frame, s, t, 30.0, seg.ROI, "A", 0.3, "")           # el overlay no falla y baja un punto
ev, t = feed(s, "BIL", t)
assert ev[-1] == "GRANTED"
print("15) C U L, puno, B I L: GRANTED (el error se recalcula al borrar)")

# 16) error sin borrar -> DENIED; puno con la secuencia vacia no hace nada ni suma fallos
s = new_session()
ev, t = feed(s, "AAA", t)
assert ev == [] and s.dec.fails == 0 and s.erased == 0 and s.dec.entered == []
ev, t = feed(s, "CULIB", t)
assert ev[-1] == "DENIED" and s.dec.fails == 1
print("16) puno con la secuencia vacia: nada y sin fallos; CULIB sin corregir: DENIED")

# 17) timeout tras borrar a traves de Session (se reinicia con el puno)
s = new_session()
ev, t = feed(s, "CU", t)
t += 3.0
s.process(None, t)
ev, t = feed(s, "A", t)
t_erase = s.dec.last_sign_time
assert s.dec.entered == ["C"]
assert s.process(None, t_erase + 4.0) is None and s.dec.entered == ["C"]
assert s.process(None, t_erase + 5.2) == "TIMEOUT"
print("17) el timeout de 5 s se reinicia con el puno")

# 18) tras el veredicto el puno no borra (GRANTED y DENIED)
s = new_session()
ev, t = feed(s, "CUBIL", t)
ev, t = feed(s, "A", t)
assert s.dec.key_state == "GRANTED" and s.dec.entered == list("CUBIL") and s.erased == 0
s = new_session()
ev, t = feed(s, "CUBLI", t)
ev, t = feed(s, "A", t, hold=20, gap=0)
assert s.dec.key_state == "DENIED" and s.erased == 0
print("18) tras GRANTED o DENIED el puno no hace nada")

# 19) registro: tipo + borrados, metricas con intentos de correccion, y formato antiguo detectado
tmp = os.path.join(tempfile.mkdtemp(), "intentos.csv")
reset_params()
s = demo.Session(clf, tmp)
s.handle_key(ord("c"), t)
ev, t = feed(s, "CUBIL", t)                                    # correcta sin borrado
for q in ("CULABIL", "CULALABIL"):                             # 1 borrado y 2 borrados
    s.handle_key(ord("r"), t)
    ev, t = feed(s, q, t)
    assert ev[-1] == "GRANTED", (q, ev)
rows = open(tmp).read().strip().split("\n")
cols = [r.split(",") for r in rows[1:]]
assert [c[-1] for c in cols] == ["0", "1", "2"] and all(c[2] == "GRANTED" for c in cols), cols
out = subprocess.run([sys.executable, os.path.join(HERE, "metricas.py"), tmp], capture_output=True, text=True).stdout
assert "con correccion:     2 intentos, GRANTED 2" in out and "sin borrado:        1 intentos" in out, out
old = os.path.join(tempfile.mkdtemp(), "intentos.csv")
open(old, "w").write("fecha,tipo,resultado,segundos,secuencia\n")
assert demo.log_format_ok(old) is False and demo.log_format_ok(tmp) is True
assert demo.log_format_ok(os.path.join(tempfile.mkdtemp(), "nuevo.csv")) is True
print("19) CSV con columna borrados, metricas separa los intentos de correccion y se detecta el CSV antiguo")
print(out)
reset_params()

print("TODO OK")
