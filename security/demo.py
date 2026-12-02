# demo.py - Sistema de seguridad en directo (Fase 5)
#
# Bucle: camara -> undistort -> ROI -> segmentacion -> features -> clasificador
#        -> decoder.py -> overlay.
#
# Uso:  python demo.py
# Orden al arrancar (la pantalla indica siempre el siguiente paso):
#   1) quita la mano de la ROI y pulsa b       -> fondo de referencia
#   2) palma sobre el cuadrado cian y pulsa p  -> color de tu piel
#   3) haz los 5 signos de la clave (C U B I L)
#   python demo.py --half 12   margen de piel mas ancho (por defecto 8): recupera zonas de la mano en
#                              sombra que salen fragmentadas en la mascara. Anota el valor usado.
#   Puno cerrado (A): borra el ultimo signo confirmado (no es de la clave; con la secuencia
#   vacia no hace nada; despues hay que retirar la mano). No se puede borrar tras el veredicto.
#
# Teclas:
#   b, p     fondo y piel (como en segmentation.py)
#   r        reset de la secuencia (tras ACCESO CONCEDIDO vuelve a pedir la clave;
#            durante el BLOQUEO no hace nada)
#   c / x    la siguiente prueba es con la clave CORRECTA / INCORRECTA (fase 6): cada intento
#            terminado (GRANTED, DENIED, LOCKED o TIMEOUT) se guarda en results/intentos.csv
#   q        salir (imprime los FPS medios y los guarda en results/fps.csv)
#   Parametros del decodificador en vivo:
#   1 / 2    ventana N      -1 / +1 frames
#   3 / 4    ratio mayoria  -0.05 / +0.05
#   5 / 6    frames de neutro M  -1 / +1
#   7 / 8    timeout        -0.5 / +0.5 s
#   9 / 0    tau del clasificador  -0.02 / +0.02
#
# La unica clave valida es CUBIL (constante KEY de decoder.py).
#
# Al dar ACCESO CONCEDIDO (GRANTED) se ve el mensaje unos segundos, se cierran la camara y las
# ventanas de la demo y se lanza el sistema propuesto (SignaFlow, camara de Abbey Road en directo,
# metodo hybrid). Al terminar el tracker el programa se cierra. Opciones:
#   python demo.py --no-flow               no lanza el tracker (para las pruebas de la fase 6, c / x)
#   python demo.py --weights RUTA.pt       pesos YOLO11n (por defecto proposed_system/models/yolo11n.pt)
#   python demo.py --output CARPETA        donde guarda el tracker sus resultados (por defecto output/abbey
#                                          en el repo; en Windows usa una carpeta fuera de OneDrive)
# Requiere el entorno del sistema propuesto (ultralytics, torch, streamlink y ffmpeg).

import os
import sys
import time
import cv2
import numpy as np

import decoder
import segmentation as seg
from cam import open_camera, driver_state
from camera import load_maps
from classifier import Classifier
from decoder import SequenceDecoder, draw_overlay
from features import extract

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                       # raiz del repo (aqui esta proposed_system/)
MODEL_FILE = os.path.join(HERE, "data", "modelo.npz")
LETTERS = ["C", "U", "B", "I", "L", "A"]      # A = puno (borrar)
NOTE_TIME = 3.0            # segundos que se ve un aviso en pantalla
N_FPS = 30                 # frames para los FPS en pantalla
LOG_FILE = os.path.join(HERE, "results", "intentos.csv")      # un intento por fila (fase 6)
FPS_FILE = os.path.join(HERE, "results", "fps.csv")           # FPS medios de cada ejecucion
LOG_HEADER = "fecha,tipo,resultado,segundos,secuencia,borrados"   # borrados = punos que borraron un signo
FPS_HEADER = "fecha,fps_medios,ms_por_frame"
END_EVENTS = ("GRANTED", "DENIED", "LOCKED", "TIMEOUT")        # eventos que cierran un intento
GRANTED_SHOW = 2.0         # segundos que se ve ACCESO CONCEDIDO antes de lanzar el tracker
FLOW_URL = "https://www.earthcam.com/world/england/london/abbeyroad/?cam=abbeyroad_uk"
FLOW_CONFIG = os.path.join(ROOT, "proposed_system", "configs", "abbey_road.json")
FLOW_OUTPUT = os.path.join(ROOT, "output", "abbey")


# ---------------------------------------------------------------- registro de pruebas
def append_row(path, header, line):
    """Anade una fila al CSV (crea la carpeta y la cabecera si hace falta)."""
    folder = os.path.dirname(path)
    if not os.path.isdir(folder):
        os.makedirs(folder)
    new = not os.path.exists(path)
    with open(path, "a") as f:
        if new:
            f.write(header + "\n")
        f.write(line + "\n")


# ---------------------------------------------------------------- por frame
def classify_mask(mask, clf):
    """Mascara 64x64 -> (etiqueta, distancia).
    None = no hay mano | "?" = mano no reconocida | "C","U","B","I","L" = signo | "A" = puno."""
    if mask is None:
        return None, 0.0
    feats = extract(mask)
    if feats is None:
        return None, 0.0
    hu, geo, hog = feats
    return clf.predict_one(hu, geo, hog)


def frame_label(roi_img, bg, lo, hi, clf):
    """ROI -> (etiqueta, distancia, pasos). Hay mano si segment() encuentra un
    contorno de al menos MIN_AREA px."""
    pasos, info = seg.segment(roi_img, bg, lo, hi, seg.DIFF_THRESH)
    mask = pasos["mascara64"] if info is not None else None
    label, dist = classify_mask(mask, clf)
    return label, dist, pasos


# ---------------------------------------------------------------- parametros en vivo
def adjust_params(key, clf):
    """Cambia un parametro del decodificador (o tau) segun la tecla. Devuelve el aviso, o None."""
    if key == ord("1"):
        decoder.WINDOW = max(3, decoder.WINDOW - 1)
    elif key == ord("2"):
        decoder.WINDOW = min(60, decoder.WINDOW + 1)
    elif key == ord("3"):
        decoder.RATIO = round(max(0.5, decoder.RATIO - 0.05), 2)
    elif key == ord("4"):
        decoder.RATIO = round(min(1.0, decoder.RATIO + 0.05), 2)
    elif key == ord("5"):
        decoder.NEUTRAL_FRAMES = max(1, decoder.NEUTRAL_FRAMES - 1)
    elif key == ord("6"):
        decoder.NEUTRAL_FRAMES = min(60, decoder.NEUTRAL_FRAMES + 1)
    elif key == ord("7"):
        decoder.TIMEOUT = max(1.0, decoder.TIMEOUT - 0.5)
    elif key == ord("8"):
        decoder.TIMEOUT = min(30.0, decoder.TIMEOUT + 0.5)
    elif key == ord("9"):
        clf.tau = round(max(0.1, clf.tau - 0.02), 3)
    elif key == ord("0"):
        clf.tau = round(min(3.0, clf.tau + 0.02), 3)
    else:
        return None
    return params_text(clf)


def params_text(clf):
    return "N=%d  ratio=%.2f  M=%d  timeout=%.1fs  tau=%.3f" % (
        decoder.WINDOW, decoder.RATIO, decoder.NEUTRAL_FRAMES, decoder.TIMEOUT, clf.tau)


# ---------------------------------------------------------------- sesion
class Session:
    """Junta el decodificador, las teclas y el registro de intentos. No usa la camara:
    se puede probar con etiquetas (demo_offline.py). La clave es siempre CUBIL (decoder.KEY).
    log_file: CSV donde se guarda cada intento (None = no se guarda)."""

    def __init__(self, clf, log_file=None):
        self.clf = clf
        self.log_file = log_file
        self.dec = SequenceDecoder()
        self.note = ""
        self.note_time = -100.0
        self.kind = ""             # "correcta" / "incorrecta": lo que se intenta en esta prueba
        self.counts = {"correcta": 0, "incorrecta": 0}
        self.t_start = None        # instante en que aparece la mano al empezar un intento
        self.erased = 0            # signos borrados con el puno en el intento actual

    def say(self, text, now):
        self.note = text
        self.note_time = now

    def process(self, label, now):
        """Procesa un frame. Devuelve el evento del decodificador (o None)."""
        if self.t_start is None and label is not None and self.dec.key_state == "INPUT":
            self.t_start = now
        before = "".join(self.dec.entered)          # el TIMEOUT borra los signos al devolverse
        event = self.dec.update(label, now)
        if event == "ERASE":
            self.erased += 1
        if event in END_EVENTS:
            seq = before if event == "TIMEOUT" else "".join(self.dec.entered)
            self.log_attempt(event, seq, now)
        return event

    def log_attempt(self, event, seq, now):
        secs = 0.0
        if self.t_start is not None:
            secs = now - self.t_start
        kind = self.kind if self.kind else "libre"
        if kind in self.counts:
            self.counts[kind] += 1
        if self.log_file:
            line = "%s,%s,%s,%.2f,%s,%d" % (time.strftime("%Y-%m-%d %H:%M:%S"), kind, event, secs, seq,
                                            self.erased)
            append_row(self.log_file, LOG_HEADER, line)
        self.say("Intento (%s): %s %s %.1fs" % (kind, event, seq, secs), now)
        self.t_start = None
        self.erased = 0

    def handle_key(self, key, now):
        """Procesa una tecla (codigo de waitKey). Devuelve True si hay que salir."""
        if key == ord("q"):
            return True
        if key == ord("r"):
            if self.dec.key_state == "LOCKED":
                self.say("Bloqueado: espera a que termine", now)
            else:
                self.dec.key_state = "INPUT"
                self.dec.message = ""
                self.dec.reset_sequence(now)
                self.t_start = None
                self.erased = 0
        elif key == ord("c"):
            self.kind = "correcta"
            self.say("Prueba: clave CORRECTA", now)
        elif key == ord("x"):
            self.kind = "incorrecta"
            self.say("Prueba: clave INCORRECTA", now)
        else:
            adjust_params(key, self.clf)                        # la linea de parametros se actualiza sola
        return False


def draw_extra(view, sess, now, roi, dist, hint):
    """Textos que no dibuja decoder.draw_overlay: parametros, avisos y distancia."""
    x, y, w, h = roi
    H = view.shape[0]
    if dist > 0:
        cv2.putText(view, "d = %.3f" % dist, (x, y + h + 32), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1)
    if hint:
        cv2.putText(view, hint, (10, H - 95), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1)
    if now - sess.note_time < NOTE_TIME:
        cv2.putText(view, sess.note, (10, H - 72), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    cv2.putText(view, params_text(sess.clf), (10, H - 48), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (255, 255, 255), 1)
    kind = sess.kind if sess.kind else "sin elegir (c / x)"
    cv2.putText(view, "Prueba: %s | correctas %d | incorrectas %d" % (
        kind, sess.counts["correcta"], sess.counts["incorrecta"]), (10, H - 120),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 200, 0), 1)


def draw_view(frame, sess, now, fps, roi, label, dist, hint):
    """Dibuja todo el feedback sobre una copia del frame."""
    view = frame.copy()
    draw_overlay(view, sess.dec, now, fps, roi, label)
    draw_extra(view, sess, now, roi, dist, hint)
    return view


# ---------------------------------------------------------------- programa principal
def log_format_ok(path):
    """False si results/intentos.csv ya existe con otra cabecera (p. ej. la de la version 1)."""
    if not os.path.exists(path):
        return True
    with open(path) as f:
        return f.readline().strip() == LOG_HEADER


def arg_half():
    """Margen de piel (niveles de Cr y Cb) con --half N; por defecto seg.MIN_HALF (el del dataset)."""
    if "--half" in sys.argv:
        return int(sys.argv[sys.argv.index("--half") + 1])
    return seg.MIN_HALF


def arg_value(name):
    """Valor que sigue a una opcion de la linea de comandos (--weights RUTA); None si no esta."""
    if name in sys.argv:
        return sys.argv[sys.argv.index(name) + 1]
    return None


def launch_flow():
    """Lanza el sistema propuesto (SignaFlow): camara de Abbey Road en directo, metodo hybrid.
    Los mismos parametros que: python -m proposed_system.signaflow analyse --live --show-camera
    --method hybrid --device auto --video URL --config abbey_road.json --output output/abbey"""
    sys.path.append(ROOT)
    options = dict(method="hybrid", device="auto", live=True, show=True, show_mask=False)
    weights = arg_value("--weights")           # None = los pesos de por defecto del sistema propuesto
    if weights:
        options["weights"] = weights
    output = arg_value("--output") or FLOW_OUTPUT
    try:
        from proposed_system.signaflow import run_flow_analysis
        report = run_flow_analysis(FLOW_URL, FLOW_CONFIG, output, **options)
    except KeyboardInterrupt:
        print("Tracker interrumpido")
        return
    except (ImportError, ValueError, OSError, RuntimeError) as exc:
        print("SignaFlow: %s" % exc)
        return
    for c in report["crossings"]:
        print("Cruces %s %s: %d" % (c["line"], c["direction"], c["count"]))
    print("Resultados del tracker en", output)


def main(flow=False):
    """flow=True: al dar GRANTED se cierra la demo y se lanza el tracker (lo activa __main__)."""
    half = arg_half()
    if not log_format_ok(LOG_FILE):
        print("ERROR: %s ya existe con otro formato (sin la columna borrados)." % LOG_FILE)
        print("Renombralo o muevelo (p. ej. a intentos_v1.csv) y vuelve a ejecutar.")
        return
    clf = Classifier.load(MODEL_FILE)
    sess = Session(clf, LOG_FILE)
    size, map1, map2 = load_maps()
    cap = open_camera()
    if not cap.isOpened():
        print("No se pudo abrir la camara")
        return
    print("Driver:", driver_state(cap))
    print("Clave actual: %s | %s" % ("-".join(decoder.KEY), params_text(clf)))
    print("Margen de piel: +-%d (por defecto %d; cambialo con: python demo.py --half N)" % (half, seg.MIN_HALF))

    roi = list(seg.ROI)
    bg = None
    bg_chroma = None
    skin_center = None
    skin_std = None
    collecting = None
    bg_frames = []
    skin_frames = []
    times = []                 # para los FPS en pantalla
    n_ready = 0                # frames con el sistema calibrado (para los FPS medios)
    t_ready = None
    proc_time = 0.0            # tiempo de procesado (segmentacion + clasificador + decoder)
    granted_at = None          # instante del GRANTED (solo con flow)
    go_flow = False            # True = hay que lanzar el tracker al salir del bucle

    cv2.namedWindow("demo")
    cv2.moveWindow("demo", 0, 0)
    cv2.namedWindow("mascara")
    cv2.moveWindow("mascara", 660, 0)

    while True:
        ok, frame = cap.read()
        if not ok:
            print("No se pudo leer un frame")
            break
        frame = cv2.remap(frame, map1, map2, cv2.INTER_LINEAR)
        now = time.time()
        times.append(now)
        if len(times) > N_FPS:
            times.pop(0)
        fps = 0.0
        if len(times) > 1:
            fps = (len(times) - 1) / (times[-1] - times[0])

        roi_img = seg.get_roi(frame, roi)

        # captura de frames para el fondo o la piel (igual que en segmentation.py)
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
                if skin_std.max() > seg.MAX_STD:
                    print("AVISO: la muestra no es uniforme (std > %d). Repite con p." % seg.MAX_STD)

        # reconocimiento
        ready = bg is not None and skin_center is not None and collecting is None
        label, dist, pasos = None, 0.0, None
        wall_in_skin = False
        t0 = time.time()
        if ready:
            lo, hi = seg.skin_range(skin_center, skin_std, half)
            wall_in_skin = bool(np.all((bg_chroma >= lo) & (bg_chroma <= hi)))
            label, dist, pasos = frame_label(roi_img, bg, lo, hi, clf)
        event = sess.process(label, now)
        if ready:
            proc_time += time.time() - t0
            n_ready += 1
            if t_ready is None:
                t_ready = now
        if event is not None:
            print("[%s] evento: %s" % (time.strftime("%H:%M:%S"), event))
        if flow and event == "GRANTED":
            granted_at = now
            sess.say("Lanzando el sistema propuesto...", now)

        # pantalla
        if collecting == "bg":
            hint = "Capturando fondo (%d/%d): no muevas nada" % (len(bg_frames), seg.N_BG)
        elif collecting == "skin":
            hint = "Capturando piel (%d/%d): palma quieta" % (len(skin_frames), seg.N_SKIN)
        elif bg is None:
            hint = "PASO 1: quita la mano de la ROI y pulsa b"
        elif skin_center is None:
            hint = "PASO 2: palma sobre el cuadrado cian y pulsa p"
        elif wall_in_skin:
            hint = "AVISO: el fondo cae en el rango de piel (mas luz)"
        else:
            hint = ""
        view = draw_view(frame, sess, now, fps, roi, label, dist, hint)
        if not ready:
            x, y, w, h = roi
            sx, sy, sw, sh = seg.sample_box(w, h)
            cv2.rectangle(view, (x + sx, y + sy), (x + sx + sw, y + sy + sh), (255, 255, 0), 1)
        cv2.imshow("demo", view)
        small = np.zeros((seg.OUT, seg.OUT), np.uint8) if pasos is None else pasos["mascara64"]
        cv2.imshow("mascara", cv2.resize(small, (256, 256), interpolation=cv2.INTER_NEAREST))

        # teclas
        key = cv2.waitKey(1) & 0xFF
        if key == ord("b"):
            bg_frames = []
            collecting = "bg"
        elif key == ord("p"):
            skin_frames = []
            collecting = "skin"
        elif key != 255:
            if sess.handle_key(key, now):
                break

        # tras ACCESO CONCEDIDO: unos segundos con el mensaje y se sale para lanzar el tracker
        if granted_at is not None:
            if sess.dec.key_state != "GRANTED":          # con r se cancela el lanzamiento
                granted_at = None
            elif now - granted_at >= GRANTED_SHOW:
                go_flow = True
                break

    cap.release()
    cv2.destroyAllWindows()
    if n_ready > 1:
        elapsed = time.time() - t_ready
        print("FPS medios (sistema calibrado): %.1f | tiempo medio de procesado: %.1f ms/frame"
              % (n_ready / elapsed, 1000 * proc_time / n_ready))
        append_row(FPS_FILE, FPS_HEADER, "%s,%.1f,%.1f" % (time.strftime("%Y-%m-%d %H:%M:%S"),
                   n_ready / elapsed, 1000 * proc_time / n_ready))
    print("Clave final: %s | %s" % ("-".join(decoder.KEY), params_text(clf)))
    if go_flow:
        launch_flow()


if __name__ == "__main__":
    main(flow="--no-flow" not in sys.argv)
