# Plan de trabajo — Sistema de seguridad

Proyecto final de **Visión por Ordenador I** (iMAT, ICAI · curso 2026/27).

## Resumen del sistema

El usuario se identifica introduciendo ante la cámara una **secuencia de 5 signos estáticos del alfabeto dactilológico de la LSE**: la palabra clave **C-U-B-I-L**. Si la secuencia es correcta y está en orden, se desbloquea el sistema propuesto.

- **Visión clásica + ML clásico** (sin deep learning): segmentación por color + features geométricas/HOG + k-NN con rechazo.
- El reconocedor conoce **6 clases**: los 5 signos de la clave (C, U, B, I, L) y el **puño (A)**, que no forma parte de la clave y borra el último signo confirmado; cualquier otra cosa se clasifica como *desconocido*.
- El decodificador es una **máquina de estados** de dos niveles (clave S0→S5 y confirmación de cada signo).

```
Cámara → Undistort → ROI → YCrCb → Máscara (piel ∧ resta de fondo) → Morfología
      → Contorno mayor → Máscara 64×64 → Features (Hu, geometría, HOG)
      → k-NN con rechazo → etiqueta por frame → Decodificador (máquina de estados)
      → ACCESO CONCEDIDO / DENEGADO
```

---

## Fases

### Fase 0 — Propuesta
- Redactar el bloque de seguridad: palabra clave CUBIL, pipeline de reconocimiento y máquina de estados.
- Diagrama de bloques del sistema.

**Hecho cuando:** la propuesta está entregada en Moodle.

### Fase 1 — Base
- Estructura del repositorio y README.
- Lectura de vídeo desde la cámara con **FPS sobreimpresos**.
- **Calibración offline** con patrón (reutilizando la Práctica 2) → `calib.npz` con matriz intrínseca K, coeficientes de distorsión y **RMS**.
- Precálculo de los mapas de corrección de distorsión (`initUndistortRectifyMap`) una sola vez y `remap` por frame.

**Hecho cuando:** se ve el vídeo en directo corregido con FPS ≥ 25.

### Fase 2 — Segmentación de la mano
- ROI fija en pantalla donde se coloca la mano.
- Conversión a **YCrCb** y umbral de piel en Cr/Cb.
- Resta con un **fondo de referencia** capturado al inicio (ROI vacía) y combinación AND con la máscara de piel.
- Morfología (apertura + cierre), selección del **contorno mayor** y relleno.
- Recorte por bounding box y normalización a **máscara binaria 64×64**.
- Ventanas de depuración de cada paso y guardado de capturas.

**Hecho cuando:** las 5 letras dan una máscara limpia en el escenario de trabajo y están guardadas las capturas de cada paso (= *secuencia de transformaciones* del informe).

### Fase 3 — Features y registro de plantillas
- Features geométricas: momentos de **Hu** (log), solidez, relación de aspecto, extensión, nº de **defectos de convexidad**.
- **HOG** sobre la máscara 64×64.
- Script de registro: ~40 frames por letra (con variación de posición y giro) → `dataset.npz`.

**Hecho cuando:** existe el dataset de C, U, B, I, L grabado en las condiciones de la demo.

### Fase 4 — Clasificador (go / no-go)
- **k-NN** (k = 3–5) con **rechazo**: si la distancia media a los vecinos supera τ → *desconocido* (τ = percentil 95 de las distancias intra-clase).
- Evaluación offline con grabaciones de **otro día y otra iluminación**: matriz de confusión.
- Comparativa opcional con SVM para el informe.

**Hecho cuando:** precisión **> 90 % por letra**, con **U y B** bien separadas.
**Si no se cumple:** ajustar features o cambiar la palabra clave a **CLIVO**.

### Fase 5 — Integración
- Bucle principal: cámara → reconocedor → `decoder.py` → overlay.
- Teclas: `r` (reset de la secuencia), `q` (salir). La clave es fija (CUBIL); no hay modo administrador.
- Ajuste en vivo de los parámetros del decodificador: ventana N, ratio de mayoría, frames de neutro M y timeout.

**Hecho cuando:** CUBIL desbloquea en directo y cualquier secuencia incorrecta se deniega.

### Fase 6 — Pruebas y métricas
- v1 (5 clases): 12 intentos con la clave correcta y 12 con claves incorrectas (el plan inicial era 20 + 20; el protocolo realizado está en el [README](../security/README.md#pruebas-y-métricas-fase-6)).
- v2 (6 clases, con puño): serie A sin puño (10 correctas + 10 incorrectas, 1 correcta excluida con motivo) y serie B con 10 intentos con corrección (se redujo el 20 + 20 inicial a 10 + 10); comparación v1 vs v2 (FRR, FAR, tiempo medio, FPS) en el README, datos en `security/results/v2/`.
- Métricas: **FRR** (falso rechazo), **FAR** (falsa aceptación), tiempo medio de introducción de la clave y **FPS medios**.
- Pruebas de robustez con otra luz y otro fondo; optimización si bajan los FPS.

**Hecho cuando:** está la tabla de resultados para el informe.

### Fase 7 — Documentación
- Figuras (hechas, en [`docs/figuras/`](figuras/), se regeneran con `python docs/figuras/generar_figuras.py`): diagrama de bloques, secuencia de transformaciones de la imagen, diagrama de estados, los 5 signos más el puño (A) y la matriz de confusión con 6 clases.
- Sección de resultados (matriz de confusión, FRR/FAR, FPS).
- Sección del sistema de seguridad en el README.
- Grabación del tramo de desbloqueo para el vídeo demo.

**Hecho cuando:** la sección *Sistema de seguridad* del informe está cerrada.

---

## Decodificador (máquina de estados)

**Nivel clave:** `INPUT (S0…S4) → verificar en S5 → GRANTED / DENIED`
- Cada signo confirmado avanza un estado; si no coincide con la clave se activa un flag de error, pero se sigue avanzando (no se revela en qué posición se falló).
- El veredicto se da al confirmar el 5.º signo: `GRANTED` o `DENIED` (se muestra 2 s).
- `DENIED` × 3 seguidos → `LOCKED` (30 s sin leer signos; después se reinicia el contador). Un `GRANTED` también lo reinicia.
- Reset: tecla `r` (no durante el bloqueo) o timeout de 5 s sin confirmar signo; el timeout no cuenta como fallo.
- **Borrado (puño A):** confirmado como cualquier signo (≥ 80 % de 15 frames), borra el último signo confirmado en cualquier posición; con la secuencia vacía no hace nada y no es fallo. Después hay que retirar la mano 10 frames y el timeout de 5 s se reinicia. No borra tras un veredicto. El error se recalcula comparando lo introducido con el prefijo de CUBIL.

**Nivel signo:** `WAIT_HAND → DETECTING → WAIT_NEUTRAL`
- Un signo se confirma si ocupa ≥ 80 % de los últimos N frames (y no es *desconocido*).
- Hay que retirar la mano M frames antes del siguiente signo (evita contar dos veces el mismo).

---

## Riesgos y mitigación

| Riesgo | Mitigación |
|---|---|
| Iluminación variable | Umbral solo en Cr/Cb; exposición y balance de blancos fijos; recalibrar piel al arrancar |
| Fondo con tonos de piel | ROI fija + fondo liso + AND con resta de fondo |
| Cara / brazo en la máscara | ROI que excluye la cara; manga larga; contorno mayor |
| Escala, rotación, posición | Normalización a 64×64; Hu invariante; registro con variación |
| Confusión U / B | Relación de aspecto y área + HOG; vigilar en la matriz de confusión |
| Falsos positivos en transiciones | Ventana de N frames + neutro obligatorio + rechazo |
| Puño en reposo dentro de la ROI borra la letra anterior | Retirar la mano de la ROI; el puño solo borra si se mantiene ≥ 80 % de 15 frames |
| Una letra de la clave tomada por el puño (borraría el signo anterior) | Sin confusiones con A en LOBO ni en `test_dia2`; vigilar la I (solo se reconoce en una postura) |
| Puño grabado en una sola sesión | Plan B: entregar la v1 (5 clases, `dataset_v1_5clases.npz`) y dejar el puño como trabajo futuro |

**Escenario fijo** desde la fase 2: mismo fondo liso, misma luz y manga larga para el dataset y la demo. La ROI está en el lado izquierdo de la imagen (ahí cae la mano derecha, porque la imagen no se espeja).

---

## Estado

Fases 0 a 6 hechas, incluida la v2 con puño (borrado del último signo) con las pruebas regrabadas el 1/12/2026. Fase 7: README y plan al día con la v2; figuras con 6 clases hechas; faltan el vídeo y el informe. La marcha del proyecto está en la tabla de estado del [README](../security/README.md#estado).
