# test_decoder.py - Prueba el decodificador con etiquetas simuladas (sin camara)
from decoder import SequenceDecoder

FPS = 30
DT = 1 / FPS


def feed(dec, letters, t, hold=20, gap=12, noise=False):
    """Simula hacer cada signo 'hold' frames y retirar la mano 'gap' frames."""
    events = []
    for s in letters:
        for k in range(hold):
            label = s
            if noise and k % 7 == 3:
                label = "?"            # algun frame mal clasificado
            e = dec.update(label, t)
            t = t + DT
            if e:
                events.append(e)
        for k in range(gap):
            e = dec.update(None, t)
            t = t + DT
            if e:
                events.append(e)
    return events, t


t = 0.0

d = SequenceDecoder()
ev, t = feed(d, "CUBIL", t, noise=True)
print("Clave correcta con ruido:", ev)
assert d.key_state == "GRANTED"

d = SequenceDecoder()
ev, t = feed(d, "CUBLI", t)
print("Orden incorrecto:", ev)
assert ev[-1] == "DENIED"

d = SequenceDecoder()
for i in range(3):
    ev, t = feed(d, "LIBUC", t)
    t = t + 2.1
    d.update(None, t)
print("3 fallos ->", d.key_state)
assert d.key_state == "LOCKED"
t = t + 31
d.update(None, t)
print("Tras 30 s ->", d.key_state)
assert d.key_state == "INPUT"

d = SequenceDecoder()
ev, t = feed(d, "CU", t)
t = t + 6
print("Timeout:", d.update(None, t), "| signos:", len(d.entered))
assert len(d.entered) == 0

d = SequenceDecoder()
ev, t = feed(d, "C", t, hold=100, gap=0)
print("C mantenida mucho tiempo:", ev)
assert len(d.entered) == 1

d = SequenceDecoder()
ev, t = feed(d, "???", t)
print("Signos desconocidos:", ev)
assert len(d.entered) == 0

d = SequenceDecoder()
ev, t = feed(d, "CUB", t)
d.reset_sequence(t)
print("Reset -> signos:", len(d.entered))
assert len(d.entered) == 0

# ------------------------------------------------------------------ puno = borrar (A)
# El puno (etiqueta "A") borra el ultimo signo confirmado y NO forma parte de la clave.

# borrar en cada posicion: se mete un signo de mas (o erroneo), se borra y se completa CUBIL
for n in range(1, 5):                                   # n signos correctos antes de borrar
    d = SequenceDecoder()
    ev, t = feed(d, "CUBIL"[:n], t)
    ev, t = feed(d, "A", t)
    assert ev == ["ERASE"] and d.entered == list("CUBIL"[:n - 1]), (n, ev, d.entered)
    ev, t = feed(d, "CUBIL"[n - 1:], t)
    assert ev[-1] == "GRANTED" and d.entered == list("CUBIL"), (n, ev)
print("Borrar en cada posicion (tras 1, 2, 3 y 4 signos) y completar: GRANTED")

# con la secuencia vacia: no hace nada, no cuenta como fallo
d = SequenceDecoder()
ev, t = feed(d, "A", t)
assert ev == [] and d.entered == [] and d.fails == 0 and d.key_state == "INPUT"
ev, t = feed(d, "AAAAA", t)
assert ev == [] and d.entered == [] and d.fails == 0 and d.key_state == "INPUT"
ev, t = feed(d, "CUBIL", t)
assert ev[-1] == "GRANTED"
print("Puno con la secuencia vacia: nada, sin fallos; luego CUBIL concede")

# el puno nunca entra en la clave: ni con 5 punos ni entremezclado
d = SequenceDecoder()
ev, t = feed(d, "CAUABAIALA", t)                       # cada signo y su borrado
assert d.entered == [] and ev.count("ERASE") == 5 and d.key_state == "INPUT"
d = SequenceDecoder()
ev, t = feed(d, "CUAUBIL", t)
assert ev[-1] == "GRANTED" and "A" not in d.entered
print("El puno no cuenta como signo de la clave")

# borrar un error y entrar CUBIL: el intento vuelve a ser valido
d = SequenceDecoder()
ev, t = feed(d, "CUL", t)                              # L en la posicion 2: error
assert d.error is True
ev, t = feed(d, "A", t)
assert d.error is False and d.entered == list("CU")
ev, t = feed(d, "BIL", t)
assert ev[-1] == "GRANTED"
d = SequenceDecoder()
ev, t = feed(d, "UA", t)                               # error en la posicion 0, borrado
assert d.error is False and d.entered == []
ev, t = feed(d, "CUBIL", t)
assert ev[-1] == "GRANTED" and d.fails == 0
print("Borrar un error y meter CUBIL: GRANTED")

# si no se borra el error, sigue siendo DENIED; y borrar un signo bueno obliga a repetirlo
d = SequenceDecoder()
ev, t = feed(d, "CUBII", t)
assert ev[-1] == "DENIED"
d = SequenceDecoder()
ev, t = feed(d, "CUBIALL", t)                          # se borra la I, pero luego L, L: sigue mal
assert ev[-1] == "DENIED" and d.entered == list("CUBLL") and d.error is True
d = SequenceDecoder()
ev, t = feed(d, "CUABIL", t)                           # se borra la U buena: faltan signos
assert d.entered == list("CBIL") and "GRANTED" not in ev and "DENIED" not in ev
print("Error no borrado -> DENIED; borrar un signo bueno obliga a repetirlo")

# no se puede borrar tras el veredicto (GRANTED / DENIED / LOCKED)
d = SequenceDecoder()
ev, t = feed(d, "CUBIL", t)
ev, t = feed(d, "A", t)
assert d.key_state == "GRANTED" and d.entered == list("CUBIL") and ev == []
d = SequenceDecoder()
ev, t = feed(d, "CUBLI", t)
assert d.key_state == "DENIED"
ev, t0 = feed(d, "A", t, hold=20, gap=0)               # < DENIED_TIME: el puno se ignora
assert ev == [] and d.key_state == "DENIED" and d.entered == list("CUBLI")
d = SequenceDecoder()
for i in range(3):
    ev, t = feed(d, "LIBUC", t)
    t = t + 2.1
    d.update(None, t)
assert d.key_state == "LOCKED"
ev, t = feed(d, "A", t)
assert ev == [] and d.key_state == "LOCKED"
print("Puno tras el veredicto (GRANTED, DENIED, LOCKED): ignorado")

# borrar no cuenta como fallo ni reinicia los fallos; los fallos siguen sumando
d = SequenceDecoder()
ev, t = feed(d, "LIBUC", t)
t = t + 2.1
d.update(None, t)
ev, t = feed(d, "CAUA", t)
assert d.fails == 1
print("El borrado no toca el contador de fallos")

# timeout tras borrar: el temporizador de 5 s se reinicia con el puno
d = SequenceDecoder()
ev, t = feed(d, "CU", t)                               # la U se confirma 17 frames antes de t
t_u = d.last_sign_time
t = t_u + 3.0
d.update(None, t)                                      # 3 s despues: aun no hay timeout
ev, t = feed(d, "A", t, hold=20, gap=0)
t_a = t
assert d.entered == ["C"]
t = t_a + 4.0                                          # 7 s desde la U, 4 s desde el puno
assert d.update(None, t) is None and d.entered == ["C"]
t = t_a + 5.2
assert d.update(None, t) == "TIMEOUT" and d.entered == []
print("Timeout de 5 s se reinicia tras borrar; vence 5 s despues del puno")

# sin timeout si la secuencia queda vacia tras borrar
d = SequenceDecoder()
ev, t = feed(d, "CA", t)
t = t + 60
assert d.update(None, t) is None and d.entered == [] and d.key_state == "INPUT"
print("Secuencia vacia tras borrar: no hay timeout")

# un puno mantenido borra UNA vez; hay que retirar la mano 10 frames antes del siguiente signo
d = SequenceDecoder()
ev, t = feed(d, "CU", t)
ev, t = feed(d, "A", t, hold=100, gap=0)
assert ev == ["ERASE"] and d.entered == ["C"]
ev, t = feed(d, "U", t, hold=20, gap=0)                # sin retirar la mano: no cuenta
assert d.entered == ["C"]
ev, t = feed(d, "", t, gap=0)
for k in range(12):
    d.update(None, t)
    t = t + DT
ev, t = feed(d, "UBIL", t)
assert ev[-1] == "GRANTED"
print("Puno mantenido borra una vez; despues hay que retirar la mano")

# falsos punos: menos del 80 % de 15 frames no borra; con ruido leve si
d = SequenceDecoder()
ev, t = feed(d, "CU", t)
ev, t = feed(d, "A", t, hold=8, gap=12)                # 8 frames: no llega a confirmar
assert ev == [] and d.entered == ["C", "U"]
frames = ["A"] * 6 + ["U"] * 6 + ["A"] * 6 + ["U"] * 6  # alterna: ninguna llega al 80 %
for lab in frames:
    d.update(lab, t)
    t = t + DT
assert d.entered == ["C", "U"]
d = SequenceDecoder()
ev, t = feed(d, "CU", t)
ev, t = feed(d, "A", t, noise=True)                    # algun "?" suelto: sigue borrando
assert ev == ["ERASE"] and d.entered == ["C"]
print("Falsos punos cortos o alternados no borran; con ruido leve si")

# "?" nunca borra
d = SequenceDecoder()
ev, t = feed(d, "CU", t)
ev, t = feed(d, "???", t)
assert d.entered == ["C", "U"]
print("Una forma no reconocida (?) no borra")

print("TODO OK")
