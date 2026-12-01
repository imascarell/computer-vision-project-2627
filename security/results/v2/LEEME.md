# Resultados v2 (6 clases, con puño) - 1/12/2026

Los CSV son los que escribió `demo.py`, sin borrar ni editar filas. Las exclusiones se aplican al calcular.
Calibración con `python demo.py --half 14` en cada serie.

| Fichero | Contenido |
|---|---|
| `intentos_A.csv`, `fps_A.csv` | Serie A, sin puño: 10 intentos con CUBIL + 10 con otras secuencias (LIBUC, UCBIL, CUBLI, BCULI, ILCUB, CBUIL, LCIUB, UBCLI, BILCU, CUIBL), alternados. 1 ejecución. |
| `intentos_B.csv`, `fps_B.csv` | Serie B, corrección con puño: 10 intentos con CUBIL, con un error a propósito (posición 1.ª a 4.ª, no registrada en el CSV; uno con dos errores y 3 borrados), borrado con el puño. 2 ejecuciones (la de 14:32:58 no tiene intentos: se cerró sin querer). |

## Exclusiones (solo lo que el usuario anotó con hora y motivo)

- Serie A, 14:27:02 (tipo `correcta`, `GRANTED`, 13,73 s, 1 borrado): el usuario empezó una secuencia equivocada en una prueba `c` y la corrigió con el puño a propósito. Anotado minutos después, no en el momento. Excluido.
- Serie A, 14:23:40 (15,60 s): el usuario no recuerda qué pasó. No se excluye.
- Serie B: ninguna exclusión.

## Cómo recalcular

```
python metricas.py results/v2/intentos_B.csv results/v2/fps_B.csv
```

Serie A sin exclusión (20 intentos): `python metricas.py results/v2/intentos_A.csv results/v2/fps_A.csv` da FRR 0 / 10, FAR 0 / 10 y 8,7 s. Para la cifra de la tabla del README, quitar antes la fila `2026-12-01 14:27:02` de una copia: FRR 0 / 9, FAR 0 / 10, 8,2 s.
