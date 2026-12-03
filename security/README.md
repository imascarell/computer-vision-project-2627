# Sistema de seguridad — Visión por Ordenador I

iMAT, ICAI · curso 2026/27 · Grupo B · [README del proyecto](../README.md)

La webcam reconoce cinco signos estáticos de la LSE para conceder el acceso. El puño permite borrar el último signo confirmado. Esta guía describe la calibración, la preparación del dataset, la demo y las pruebas.

[Plan del sistema de seguridad](../docs/PLAN_SISTEMA_SEGURIDAD.md) · [Resultados de las pruebas](results/v2/LEEME.md)

## Estructura

Rutas y comandos de esta guía referidos a la raíz del repositorio.

```
.
├── calibration/            # Calibración de la cámara (offline)
│   ├── pattern/            # Patrón de calibración (PDF para imprimir)
│   └── images/             # Fotos del patrón tomadas con la cámara de la demo
├── security/               # Sistema de seguridad
│   ├── cam.py, camera.py, camera_settings.py  # Cámara fija (WB y exposición), undistort y FPS
│   ├── segmentation.py     # Segmentación de la mano -> máscara 64x64
│   ├── features.py         # Features de una máscara 64x64 (Hu, geometría, HOG)
│   ├── register.py         # Registro del dataset de letras (C, U, B, I, L y puño A)
│   ├── classifier.py       # k-NN con rechazo ("?")
│   ├── entrenar.py         # Entrena el modelo final -> data/modelo.npz
│   ├── eval_clasificador.py  # Evaluación offline (matriz de confusión)
│   ├── decoder.py          # Máquina de estados que decodifica la secuencia de signos
│   ├── test_decoder.py     # Prueba del decodificador con etiquetas simuladas
│   ├── demo.py             # Sistema completo en directo (cámara -> desbloqueo)
│   ├── demo_offline.py     # Prueba de la demo sin cámara
│   ├── metricas.py         # FRR, FAR, tiempo medio y FPS a partir de results/
│   ├── results/            # intentos.csv y fps.csv (los escribe demo.py); fase6/ = v1, v2/ = v2 (6 clases)
│   ├── data/               # Dataset de plantillas y modelo entrenado
│   └── captures/           # Capturas de cada paso del procesado (para el informe)
├── proposed_system/        # Sistema propuesto
├── docs/                   # Plan de trabajo y documentación
│   └── figuras/            # Figuras del informe y generar_figuras.py
└── requirements.txt
```

## Instalación

Para la demo completa, activa el entorno de Python 3.12 y ejecuta este comando desde la raíz del repositorio.

```bash
python -m pip install -r requirements.txt
```

Si solo vas a usar seguridad con `--no-flow` o calibración, basta con `python -m pip install -r proposed_system/requirements-flow.txt` (Python 3.10 o superior).

## Uso

### Cámara con corrección de distorsión y FPS

```bash
cd security
python camera.py
```

Abre la cámara con `security/cam.py` (DirectShow en Windows, balance de blancos manual a 4000 K y exposición manual −4; con los ajustes automáticos el color del fondo se movía ~20 puntos en Cr al entrar la mano, y con estos ~2) a 640×480 (la misma resolución que la calibración; si no coincide, se para con un error), corrige la distorsión con `calibration/calib.npz` y muestra los FPS. Los mapas de corrección se calculan una sola vez al arrancar y en cada frame solo se hace un `remap`.

- `u`: alterna imagen corregida / original.
- `s`: guarda original, corregida y diferencia amplificada en `security/captures/` (avisa si se detecta el tablero de calibración).
- `c`: dibuja las esquinas del tablero de calibración y avisa si lo detecta (para las capturas). Prueba 6×9 y 6×8 esquinas interiores (`PATTERNS` en `camera.py`).
- `e` / `d`: sube / baja la exposición (si la imagen sale oscura, la pantalla avisa).
- `q`: salir (imprime los FPS medios con y sin corrección).

### Prueba de ajustes de la cámara (fase 2)

```bash
cd security
python camera_settings.py
```

Comprueba si el balance de blancos y la exposición quedan fijos cuando entra la mano: mide durante 10 s el brillo (Y) y el color (Cr, Cb) de un parche estático y dice si es ESTABLE o INESTABLE. Las teclas solo funcionan con la ventana de la cámara seleccionada: `w`/`a` balance de blancos manual/automático, `+`/`-` temperatura, `x`/`z` exposición manual/automática, `e`/`d` exposición, `l` medir, `p` ventana de ajustes del driver, `q` salir. La línea "Driver" muestra el estado real de la cámara (los ajustes se quedan guardados entre ejecuciones).

### Segmentación de la mano (fase 2)

```bash
cd security
python segmentation.py
```

Pipeline sobre la ROI: YCrCb → piel (umbral en Cr y Cb) → resta del fondo de referencia → AND de ambas → morfología (apertura + cierre) → contorno mayor relleno → recorte cuadrado → máscara binaria 64×64. La ventana `pasos` muestra los 7 pasos a la vez y la ventana `segmentacion` indica siempre el siguiente paso.

Orden al arrancar:

1. Quitar la mano de la ROI y pulsar `b`: promedia 30 frames como fondo de referencia.
2. Poner la palma sobre el cuadrado cian y pulsar `p`: calibra el Cr/Cb de la piel (centro ± max(3 desviaciones, margen mínimo)) con 15 frames.
3. Poner un signo en la ROI y pulsar `s`: guarda una imagen por paso en `security/captures/seg_NN_*.png` (solo si hay mano).

Otras teclas: `i` `k` `j` `l` mueven la ROI (invalida el fondo), `t` / `g` suben / bajan el umbral de la resta de fondo, `r` / `f` amplían / estrechan el margen de la piel, `e` / `d` cambian la exposición (invalida fondo y piel) y `q` sale e imprime los valores finales para copiarlos a las constantes. La pantalla avisa si el color del fondo cae dentro del rango de piel (entonces el umbral de piel no separa nada: más luz o `f`).

### Features y registro del dataset (fase 3)

```bash
cd security
python features.py        # prueba sin cámara con las 5 capturas elegidas de la fase 2
python register.py        # graba data/dataset.npz (si existe, continúa)
python register.py --resumen   # sin cámara: tabla de features y montaje (captures/dataset_montaje.png)
python register.py --recalcular   # sin cámara: recalcula las features desde las máscaras guardadas
```

`features.py` calcula, sobre la máscara 64x64: 7 momentos de Hu (−log10 de la magnitud, sin signo: con signo Hu5–Hu7 cambiaban de signo entre frames de la misma letra), solidez, relación de aspecto, extensión, nº de defectos de convexidad (profundidad ≥ 3 px) y HOG (celda 8, bloque 16, 1764 valores). El HOG se calcula a mano con numpy (gradiente [-1,0,1], 9 orientaciones sin signo, bloques 2x2 celdas con norma L2) porque OpenCV 5.1 ya no incluye `HOGDescriptor`.

`register.py` graba 40 frames por letra (4 bloques de 10: centrada, más/menos antebrazo visible, giro a un lado, giro al otro). Mover la mano sin girarla no cambia la máscara 64x64 (el recorte se centra en la mano). Un frame se guarda solo si hay mano, no toca el borde de la ROI salvo por donde entra el antebrazo (abajo, tambien en la B desde que la ROI esta a la izquierda), la mano está quieta (IoU ≥ 0,85 con el frame anterior durante 5 frames) y es distinta de la última guardada (IoU < 0,95). Teclas: `b` fondo, `p` piel, `1`-`6` letra (C U B I L A; la 6 es el puño), espacio empezar/pausar, `x` borrar la letra, `t`/`g` y `r`/`f` umbrales (solo sin grabar), `q` guardar y salir. El `.npz` guarda máscaras, etiquetas, features, bloque, rango de piel, umbral de resta, ROI y exposición. `--out nombre.npz` graba otro fichero (p. ej. otro día u otra luz, para evaluar en la fase 4).

### Clasificador (fase 4)

```bash
cd security
python eval_clasificador.py [--guardar]   # evaluación offline (matriz de confusión)
python entrenar.py                        # entrena con todo el dataset -> data/modelo.npz
```

`classifier.py` es un k-NN (k = 3) sobre el HOG de la máscara. La distancia media a los 3 vecinos más cercanos se compara con un umbral tau (percentil 95 de las distancias entre muestras de la misma letra en otros bloques): si lo supera, la etiqueta es `"?"` (hay mano pero no es ninguno de los 5 signos). La evaluación `eval_clasificador.py` es anidada con bloques (leave-one-block-out), con una sola sesión de grabación, así que es optimista: 100 % global, 100 % en cada letra y sin confusiones U↔B. Con el dataset de la v1 (casa 3, 5 clases) tau (P95) valía 0,556; con el de 6 clases (v2) vale 0,544 y la evaluación sigue en 100 % global, sin que ninguna letra se tome por A. En una prueba aproximada (dejar una letra fuera del entrenamiento) con tau P95 no se acepta ningún frame de la letra ausente en ninguna de las 5 letras (con P99 se aceptaría el 7,5 % de las I). La pareja más parecida es U↔I: distancia HOG normalizada ~0,72 entre ellas frente a 0,29-0,44 dentro de cada letra (el resto de parejas, ≥ 0,84). Subir tau a P97 con el modelo de casa 3 y probar en grabaciones de otras sesiones pasaba de 3 a 22 confusiones U↔I (casa 1), por eso se mantiene P95. **El modelo depende de la sesión:** el entrenado con el dataset del aula rechazó el 47 % de los frames de una grabación de casa (94 de 200, ninguno confundido). La falsa aceptación de la secuencia completa se mide en la fase 6.

### Demo en directo (fase 5)

```bash
cd security
python demo.py --half 14            # sistema completo con la cámara (--half N: margen de piel, 8 por defecto, 14 en las pruebas v2); al conceder el acceso lanza Abbey Road
python demo.py --half 14 --no-flow  # solo seguridad, sin lanzar Abbey Road (pruebas c / x de la fase 6)
python demo_offline.py              # misma lógica sin cámara (máscaras del dataset y cámara simulada)
```

En la comprobación con macOS y los datos del repositorio, `demo_offline.py` falla en el primer caso, «CUBIL con ruido». Para comprobar el decodificador sin cámara, ejecuta `python test_decoder.py`.

Bucle: cámara → undistort → ROI → segmentación → features → clasificador → `decoder.py` → pantalla. Orden al arrancar: quitar la mano de la ROI y pulsar `b` (fondo); palma sobre el cuadrado cian y pulsar `p` (piel); hacer los 5 signos. La única clave válida es **CUBIL**; cualquier otra secuencia se deniega. Teclas: `r` reinicia la secuencia (no funciona durante el bloqueo), `q` sale e imprime los FPS medios, `c` / `x` marcan si el siguiente intento es con la clave correcta o con una incorrecta (para la fase 6). Parámetros en vivo: `1`/`2` ventana N, `3`/`4` ratio de mayoría, `5`/`6` frames de neutro M, `7`/`8` timeout, `9`/`0` tau del clasificador.

**Decodificador.** Cada signo se confirma cuando ocupa ≥ 80 % de los últimos 15 frames (y no es `"?"`); después hay que retirar la mano 10 frames. Si un signo no coincide con la clave, solo se anota un error interno: el sistema no dice en qué posición falló. El veredicto se da cuando se han confirmado los 5 signos: `GRANTED` si todos coinciden en orden y `DENIED` en caso contrario (se muestra 2 s y se vuelve a pedir la clave). Tres `DENIED` seguidos producen `LOCKED`: 30 s sin leer signos, y al terminar se reinicia el contador. Un `GRANTED` también reinicia el contador. Si pasan 5 s sin confirmar un signo se borra lo introducido (`TIMEOUT`), que no cuenta como fallo.

**Borrado con el puño (A).** El puño no pertenece a la clave. Se confirma como cualquier signo (≥ 80 % de 15 frames) y borra el último signo confirmado, en cualquier posición; con la secuencia vacía no hace nada y no es un fallo. Después hay que retirar la mano 10 frames y el timeout de 5 s se reinicia. Tras un veredicto (`GRANTED`, `DENIED`, `LOCKED`) no borra. El error se recalcula comparando lo introducido con el prefijo de CUBIL, así que corregir un signo mal puesto evita el `DENIED`. En pantalla bajan los 5 puntos de progreso y aparece «signo borrado». `intentos.csv` tiene ahora la columna `borrados`. **Riesgo:** un puño en reposo dentro de la ROI borra la letra anterior, y un puño falso (o una letra tomada por A) sube el FRR.

**Conexión con Abbey Road.** Tras `GRANTED` se ve ACCESO CONCEDIDO 2 s, se cierran la cámara y las ventanas de la demo y se lanza el sistema propuesto (directo de Abbey Road, método `hybrid`, vista de la cámara con la máscara oculta, como `python -m proposed_system.signaflow analyse --live --show-camera ...`). Al terminar el tracker el programa se cierra. Durante esos 2 s, `q` sale sin lanzarlo y `r` cancela el lanzamiento. `--weights RUTA` indica los pesos YOLO11n si no están en `proposed_system/models/yolo11n.pt`, `--output CARPETA` cambia la carpeta de resultados del tracker (por defecto `output/abbey`) y `--no-flow` desactiva el lanzamiento. En Windows, con el repositorio dentro de una carpeta sincronizada con OneDrive, el tracker terminó con `[WinError 5] Acceso denegado` al borrar `.analisis-en-curso` en la carpeta de salida; usa `--output` con una carpeta fuera de OneDrive. **Aviso:** el tracker se ejecuta en el mismo proceso, así que `demo.py` debe lanzarse con el entorno virtual activo que tiene las dependencias de los dos sistemas (`requirements.txt` de la raíz) y con FFmpeg disponible para el directo. No instala nada: si falta algo, tras ACCESO CONCEDIDO aparece una línea `SignaFlow: ...` y el programa termina. Los resultados del tracker se guardan en `output/abbey`.

**Limitación conocida:** si el color del fondo cae dentro del rango de piel (pared beige con luz amarilla, por ejemplo), el filtro de piel no separa y la segmentación depende casi solo de la resta de fondo, que se ve afectada por las sombras. La pantalla avisa de este caso. Se recomienda fondo liso y neutro con luz estable.

**Margen de piel (`--half`).** El filtro de piel acepta el color calibrado con `p`, más o menos max(3σ, N) niveles en Cr y Cb (YCrCb; el brillo no cuenta), con N = `--half` (8 por defecto, 14 en las pruebas v2). Para que separe la mano del fondo, el color del fondo debe quedar fuera de ese rango: diferir de la piel en más de N niveles en Cr o en Cb. Subir N de 8 a 14 recupera zonas de la propia mano que quedan en sombra (con 8 fragmentaban la máscara), pero exige un fondo más distinto de la piel: con la pared blanca de las pruebas el margen es de solo unos pocos niveles (1-3 según la calibración de cada sesión).

### Pruebas y métricas (fase 6)

```bash
cd security
python demo.py            # pulsar c o x antes de cada intento; q al terminar
python metricas.py        # lee results/intentos.csv y results/fps.csv
```

`demo.py` añade una fila a `results/intentos.csv` por intento (`fecha,tipo,resultado,segundos,secuencia,borrados`; si el fichero tiene la cabecera antigua, la demo se niega a arrancar). `python metricas.py [intentos.csv [fps.csv]]` acepta otros ficheros. `metricas.py` calcula: **FRR** = intentos con clave correcta que no dan `GRANTED` / intentos correctos; **FAR** = intentos con clave incorrecta que dan `GRANTED` / intentos incorrectos; tiempo medio, mínimo y máximo de los `GRANTED` correctos; y los FPS medios de `fps.csv`. Si hay 0 falsas aceptaciones con n ≥ 10 intentos, imprime también una cota superior (regla de tres). Protocolo realizado: 12 intentos con CUBIL y 12 con otras secuencias formadas con las 5 letras (10 distintas; UCBIL y CCBIL se repiten), alternando correctas e incorrectas para no activar el bloqueo, en casa, con el portátil hacia la cortina y la luz en la cara (las condiciones del dataset). Un intento extra sin tipo no cuenta. Datos en `security/results/fase6/`.

| Métrica | Resultado |
|---|---|
| Evaluación offline, un bloque fuera (optimista) | 100 % global, 200 muestras (casa 3) |
| Modelo del aula sobre una grabación de casa | 47 % de frames rechazados, 0 confundidos (dependencia de sesión) |
| FRR | 0 / 12 = 0,0 % |
| FAR | 0 / 12 = 0,0 % (cota superior al 95 % ~25 %, regla de tres) |
| Tiempo medio de introducción | 8,3 s (mín 7,4, máx 10,0; n = 12) |
| FPS medios | 24,5 (limitado por la cámara; procesado 3,1 ms/frame) |

**v2 (6 clases, con puño).** Dataset de 240 muestras (40 por clase; tau = 0,544) y demo con `--half 14` (margen de piel más ancho: con 8 las sombras de la propia mano fragmentaban la máscara). El puño se grabó en una sola sesión y en el sitio donde se hizo la demo. La v1 (5 clases, tau 0,556) se conserva en `data/dataset_v1_5clases.npz` y `data/modelo_v1_5clases.npz`. Las pruebas se grabaron el 1/12/2026 en dos series, cada una con su calibración (`b` y `p`). Datos en `security/results/v2/` (ficheros tal como los escribió la demo; las exclusiones se aplican al calcular y están en `security/results/v2/LEEME.md`):

- `intentos_A.csv` y `fps_A.csv`: **serie A, sin puño.** 10 intentos con CUBIL y 10 con otras secuencias formadas con las 5 letras (LIBUC, UCBIL, CUBLI, BCULI, ILCUB, CBUIL, LCIUB, UBCLI, BILCU, CUIBL), alternando correctas e incorrectas para no activar el bloqueo.
- `intentos_B.csv` y `fps_B.csv`: **serie B, corrección con puño.** 10 intentos con CUBIL en los que se metió un error a propósito (posición 1.ª a 4.ª; uno con dos errores), se borró con el puño y se terminó CUBIL. La posición de cada error no se registró en el CSV.

| Métrica | v1 (5 clases) | v2 serie A (6 clases, sin puño) | v2 serie B (con corrección) |
|---|---|---|---|
| Intentos | 12 + 12 | 9 + 10 (un correcto excluido) | 10 |
| FRR | 0 / 12 = 0,0 % | 0 / 9 = 0,0 % | 0 / 10 = 0,0 % |
| FAR | 0 / 12 = 0,0 % (cota ~25 %) | 0 / 10 = 0,0 % (cota ~30 %) | no se midió |
| Tiempo medio | 8,3 s (n = 12) | 8,2 s (mín 6,9, máx 15,6; n = 9) | 14,2 s (mín 10,2, máx 24,6; n = 10) |
| Intentos con borrados > 0 sin querer | no existía el puño | 0 de 19 | 10 de 10 con borrado (12 borrados, todos intencionados) |
| FPS medios | 24,5 | 25,0 (procesado 3,0 ms/frame; 1 ejecución) | 24,8 (24,5 y 25,0; 2 ejecuciones) |

Cómo leer la tabla: las condiciones no son idénticas (otro tau, `--half 14`, otro día) y las muestras son pequeñas (la cota del FAR con 0 errores es ~30 % con 10 intentos y ~25 % con 12), así que no se atribuye ninguna diferencia entre v1 y v2 al puño: en la serie A no hubo ningún fallo ni ningún `TIMEOUT`, y ningún borrado no deseado en 19 intentos. El tiempo de la serie B incluye el error, el borrado y la retirada de la mano, por lo que no es comparable con el de la serie A ni con el de la v1. La serie B solo dice que, cuando el usuario se equivoca y borra con el puño, termina la clave (10 de 10); no es un FRR comparable.

**Criterio de exclusión.** Solo cuentan como fallo del usuario los intentos que anotó con hora y motivo; todo lo demás, incluido un `TIMEOUT`, es fallo del sistema. En la serie A se excluyó 1 intento correcto (14:27:02): empezó una secuencia equivocada en una prueba `c` y la corrigió con el puño a propósito (anotado minutos después, no en el momento). Con ese intento incluido saldría FRR 0 / 10 y 8,7 s (n = 10). El primer intento (14:23:40, 15,6 s) no se excluye porque el usuario no recuerda qué pasó. En la serie B no se excluyó nada; `fps_B.csv` incluye una ejecución sin intentos (14:32:58, cerrada sin querer).

### Limitaciones

- **Dependencia de la sesión:** el dataset hay que grabarlo con la luz, el fondo y la posición de cámara de uso. Con el modelo del aula sobre una grabación de casa se rechazó el 47 % de los frames, y entre dos grabaciones de casa cambió la postura de la I (el modelo de la primera rechazaba el 100 % de las I de la segunda).
- **Fondo y luz:** el fondo debe ser plano y uniforme, con pocos objetos (los de color parecido a la piel o que se muevan pueden entrar en la máscara), sin sombras dentro de la ROI, con luz estable y de un color claramente distinto al de la piel (más de N niveles de Cr o de Cb, ver «Margen de piel»). Una zona más sombreada del fondo coincidía con la sombra de los dedos y la resta de fondo perdía un dedo (la U se leía como I). Si el color del fondo cae en el rango de piel (pared beige con luz amarilla) el filtro de piel tampoco separa.
- **Pareja crítica U↔I:** con los dos dedos de la U pegados la máscara parece una I (con un dataset anterior, en directo la U dio 72 %, 50 % y 100 % en tres intentos); en el dataset la U se graba con hueco visible entre los dedos. Subir tau empeora esta confusión.
- **Bloqueo de 30 s:** tras 3 denegaciones seguidas el sistema se bloquea; un usuario legítimo que falle tres veces espera 30 s. En las pruebas no se activó porque se alternaron intentos correctos e incorrectos.
- **Puño (v2):** (a) la I solo se reconoce bien en una postura (dedo índice fino y mano girada); de frente, o con el antebrazo entrando en diagonal, la máscara gana un lóbulo lateral y se rechaza (d = 0,636 > tau 0,544). Una I tomada por A borraría el signo anterior; no se observó en los 200 frames de `test_dia2`. (b) Las 40 muestras del puño son muy homogéneas y se grabaron en una única sesión; no hay prueba del puño con otra luz o en otro día. (c) Un puño en reposo dentro de la ROI borra la letra anterior. (d) El tau bajó de 0,556 a 0,544 y subió algo el rechazo (en `test_dia2`, 40,5 % frente a 34 %; la U se rechazó un 82,5 %). (e) Con `--half 14` el margen respecto a la pared blanca (Cr 128, Cb 126-127) es de solo 1 nivel: con una pared más amarillenta el filtro de piel dejaría de separar (la demo avisa).
- **Muestra pequeña:** v1 con 12 + 12 intentos y v2 con 9 + 10 (serie A) y 10 de corrección (serie B), de una persona, con la mano derecha y manga larga. El FAR solo se prueba con secuencias de las 5 letras conocidas, que es lo que acepta el sistema. El tiempo medio depende del ritmo (~1 s por signo y ~1 s para retirar la mano).

### Figuras (fase 7)

```bash
python docs/figuras/generar_figuras.py
```

Genera en `docs/figuras/` (usa Matplotlib, incluido en `requirements.txt`, y lee `security/captures/` y `security/data/dataset.npz`):

- [`diagrama_bloques.png`](../docs/figuras/diagrama_bloques.png): pipeline completo, de la cámara al veredicto.
- [`secuencia_transformaciones.png`](../docs/figuras/secuencia_transformaciones.png): los 7 pasos de la segmentación (letra C, captura de la fase 2).
- [`letras_roi_mascara.png`](../docs/figuras/letras_roi_mascara.png): las 5 letras (capturas de la fase 2) y el puño A (captura `seg_08`, de la v2): ROI y máscara 64×64.
- [`diagrama_estados.png`](../docs/figuras/diagrama_estados.png): máquina de estados del decodificador (nivel clave y nivel signo).
- [`matriz_confusion.png`](../docs/figuras/matriz_confusion.png): evaluación offline anidada con las 6 clases (C U B I L + puño A), un bloque fuera, sin rechazo (240/240; optimista, una sola sesión).

### Prueba del decodificador (sin cámara)

```bash
cd security
python test_decoder.py
```

## Calibración de la cámara

Se usa la cámara del portátil a una resolución fija. La calibración se hace con la **misma cámara y la misma resolución** que la demo.

Patrón impreso: tablero de **7×9 cuadros**, es decir, **6×8 esquinas interiores** (`PATTERN = (6, 8)`); es el que detecta OpenCV con la cámara. El PDF de `calibration/pattern/` es de 10×7 cuadros de 25 mm (9×6 esquinas), pero la copia impresa no coincide con él. El tamaño del cuadro se mide con regla sobre el papel impreso.

- Imprimir al 100 % (tamaño real, sin "ajustar a página").
- Pegarlo sobre un cartón rígido.
- Medir un cuadro con una regla y usar esa medida en la calibración.

La imagen no se voltea en ningún punto del proyecto: calibración, dataset y demo usan el flujo de la cámara tal como llega.

### Calibración

```bash
cd calibration
python calibrate.py
```

Calcula K, la distorsión y el RMS con las imágenes de `calibration/images/` y guarda `calibration/calib.npz`.
Resultado actual (17 imágenes, 640×480, cuadro de 25 mm): **RMS = 0,114 px**, fx ≈ 578, fy ≈ 578, cx ≈ 315, cy ≈ 257, distorsión radial muy pequeña (k1 ≈ 0,009; k2 ≈ −0,045).
`cornerSubPix` usa una ventana de 5 px porque los cuadros miden unos 12 px en la imagen; con 11 px el RMS sube a ≈ 5 px.

### Figura de la corrección

```bash
cd calibration
python distortion_map.py
```

Genera `calibration/mapa_desplazamiento.png`: cuánto mueve la corrección a cada píxel. Con esta cámara el máximo es de unos 2,9 px, en las esquinas, y es 0 en el centro, así que la imagen corregida apenas se distingue de la original a simple vista.

### Captura de imágenes

```bash
cd calibration
python capture.py
```

Con `s` se guarda la imagen (solo si se detecta el tablero) en `calibration/images/`; con `q` se sale. Hacen falta unas 15–20 imágenes variando distancia, inclinación y posición del tablero, incluyendo los bordes y las esquinas del encuadre.

## Estado

| Fase | Contenido | Estado |
|---|---|---|
| 0 | Propuesta | Hecha |
| 1 | Base: cámara, FPS, calibración y undistort | Hecha (30 FPS con y sin corrección, RMS 0,114 px) |
| 2 | Segmentación de la mano | Hecha (las 5 letras dan máscara limpia; capturas en `security/captures/seg_*`) |
| 3 | Features y registro de plantillas | Hecha (`security/data/dataset.npz`: 240 muestras, 40 por clase, las 5 letras + puño A, casa 3: portátil hacia la cortina, luz en la cara, ROI a la izquierda y exposición de la demo; los anteriores se conservan como `dataset_aula.npz` y `dataset_casa1.npz`) |
| 4 | Clasificador k-NN | Hecha (HOG, k = 3, tau = P95 = 0,544 con 6 clases; 100 % en evaluación offline optimista, sin confusiones con A; `security/data/modelo.npz`) |
| 5 | Integración | Hecha (CUBIL desbloquea en directo y CUBLI se deniega; ~25 FPS, 3-4 ms de procesado por frame) |
| 6 | Pruebas y métricas | Hecha. v1: 12 + 12 intentos, FRR 0 %, FAR 0 %, 8,3 s. v2 (con puño, regrabada el 1/12/2026): serie A 9 + 10 intentos, FRR 0 %, FAR 0 %, 8,2 s; serie B 10 de 10 correcciones con puño llegan a `GRANTED` |
| 7 | Documentación | En curso (README, plan y figuras al día con la v2; faltan vídeo e informe) |
