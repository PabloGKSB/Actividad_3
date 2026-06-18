````markdown
# Actividad 3 - Mochila Extendida con Algoritmo Genético en CUDA

## Integrantes

- Simón Cifuentes
- Felipe Arellano
- Pablo Gomez
- Sofia Henriquez
- Sebastian Muñoz

---

## Descripción general

Este proyecto implementa un algoritmo genético para resolver una versión extendida del problema de la mochila utilizando C++ y CUDA. El objetivo es maximizar el valor total de los ítems seleccionados, respetando restricciones de peso, volumen, categorías, incompatibilidades y dependencias entre ítems.

La implementación considera tres variantes:

| Variante | Descripción |
|---|---|
| `cpu` | Algoritmo genético secuencial ejecutado en CPU. Se utiliza como línea base de comparación. |
| `cuda_basica` | Versión CUDA funcional que paraleliza en GPU las etapas principales del algoritmo genético mediante kernels simples. |
| `cuda_optimizada` | Versión CUDA optimizada que incorpora reducción paralela, Warp Shuffle, memoria compartida para parciales y mayor paralelismo interno. |

El programa permite ejecutar experimentos con distintas instancias, tamaños de población, número de generaciones, tamaños de bloque y semillas reproducibles.

---

## Problema resuelto

El problema corresponde a una mochila extendida. Cada ítem posee:

- ID.
- Valor.
- Peso.
- Volumen.
- Categoría.

Además, existen restricciones adicionales:

- Capacidad máxima de peso.
- Capacidad máxima de volumen.
- Restricciones mínimas o máximas por categoría.
- Pares de ítems incompatibles.
- Dependencias obligatorias entre ítems.

Cada solución se representa como un cromosoma binario, donde cada posición indica si un ítem fue seleccionado o no.

---

## Restricciones consideradas

Las restricciones se dividen en duras y blandas.

### Restricciones duras

Estas restricciones deben cumplirse obligatoriamente en la solución final:

- Peso total dentro de la capacidad máxima.
- Volumen total dentro de la capacidad máxima.
- Sin pares incompatibles seleccionados simultáneamente.
- Sin dependencias incumplidas.

### Restricciones blandas

Las reglas por categoría se consideran restricciones blandas. Pueden incumplirse temporalmente durante la evolución del algoritmo, pero reciben penalización dentro de la función de aptitud.

---

## Función de aptitud

La función de aptitud utiliza valores normalizados para evitar mezclar componentes en escalas distintas.

```text
valor_norm = valor_total / suma_total_valores

restricciones_norm = 0.25 * exceso_peso_norm
                    + 0.25 * exceso_volumen_norm
                    + 0.20 * violaciones_categoria_norm
                    + 0.15 * incompatibilidades_norm
                    + 0.15 * dependencias_norm

fitness = 0.70 * valor_norm - 0.30 * restricciones_norm
````

La combinación principal usa pesos que suman `1.0`:

```text
0.70 + 0.30 = 1.0
```

La combinación interna de restricciones también suma `1.0`:

```text
0.25 + 0.25 + 0.20 + 0.15 + 0.15 = 1.0
```

Esta formulación permite comparar soluciones de forma más estable, considerando valor total y penalización por incumplimiento de restricciones.

---

## Algoritmo genético

El algoritmo genético implementa las siguientes etapas:

1. Generación de población inicial.
2. Evaluación de aptitud.
3. Selección por torneo.
4. Cruzamiento.
5. Mutación.
6. Reparación de factibilidad.
7. Actualización de nueva generación.
8. Elitismo.
9. Registro del mejor individuo factible.

### Selección por torneo

La selección por torneo utiliza `15` candidatos elegidos de forma uniforme dentro de la población. El mejor candidato se selecciona considerando factibilidad y fitness.

### Cruzamiento

El cruzamiento combina dos padres para generar nuevos hijos. En las variantes CUDA, esta etapa se realiza mediante kernels específicos.

### Mutación

La mutación se aplica con probabilidad `0.15` por individuo. Si un individuo es seleccionado para mutar, se invierte un gen aleatorio.

### Reparación de factibilidad

La reparación se aplica para asegurar que la solución final cumpla las restricciones duras. El proceso considera dependencias, incompatibilidades y excesos de peso o volumen.

---

## Variantes implementadas

### `cpu`

La variante CPU ejecuta el algoritmo genético de forma secuencial. Incluye generación de población, evaluación de fitness, selección, cruzamiento, mutación, reparación, elitismo y registro del mejor factible.

Esta variante se utiliza como línea base para calcular speed-up respecto de las versiones CUDA.

### `cuda_basica`

La variante CUDA básica paraleliza las etapas principales del algoritmo genético usando kernels simples:

* Evaluación de fitness en GPU.
* Selección por torneo en GPU.
* Cruzamiento en GPU.
* Mutación en GPU.
* Actualización de nueva generación en GPU.

En esta versión, la evaluación de fitness utiliza un hilo por individuo.

### `cuda_optimizada`

La variante CUDA optimizada mantiene la lógica paralela de la versión básica, pero incorpora estrategias de optimización:

* Evaluación de fitness con un bloque por individuo.
* Reducciones internas con Warp Shuffle.
* Uso de memoria compartida para parciales entre warps.
* Búsqueda del mejor individuo factible en GPU.
* Mayor paralelismo en la construcción de la nueva generación.
* Ajuste del tamaño de bloque.

Esta variante permite comparar el impacto de técnicas CUDA avanzadas frente a una implementación CUDA funcional básica.

---

## Distribución CPU/GPU

| Etapa                                 |         CPU |                                     GPU |
| ------------------------------------- | ----------: | --------------------------------------: |
| Carga de instancia                    |          Sí |                                      No |
| Inicialización de población           |          Sí |                                      No |
| Evaluación de fitness CPU             |          Sí |                                      No |
| Evaluación de fitness CUDA básica     |          No |                                      Sí |
| Evaluación de fitness CUDA optimizada |          No |                                      Sí |
| Selección por torneo                  | Sí en `cpu` | Sí en `cuda_basica` y `cuda_optimizada` |
| Cruzamiento                           | Sí en `cpu` | Sí en `cuda_basica` y `cuda_optimizada` |
| Mutación                              | Sí en `cpu` | Sí en `cuda_basica` y `cuda_optimizada` |
| Actualización de nueva generación     | Sí en `cpu` | Sí en `cuda_basica` y `cuda_optimizada` |
| Reparación de factibilidad            |          Sí |                                      No |
| Escritura de resultados               |          Sí |                                      No |

---

## Kernels CUDA principales

La implementación CUDA se organiza en kernels separados por función:

| Kernel / función                 | Propósito                                                      |
| -------------------------------- | -------------------------------------------------------------- |
| `fitnessBasicoKernel`            | Evalúa fitness en CUDA básica con un hilo por individuo.       |
| `fitnessOptimizadoKernel`        | Evalúa fitness en CUDA optimizada con un bloque por individuo. |
| `tournamentPairsBasicKernel`     | Selección por torneo en CUDA básica.                           |
| `tournamentPairsOptimizedKernel` | Selección por torneo en CUDA optimizada.                       |
| `crossoverBasicKernel`           | Cruzamiento en CUDA básica.                                    |
| `crossoverOptimizedKernel`       | Cruzamiento en CUDA optimizada.                                |
| `mutationBasicKernel`            | Mutación en CUDA básica.                                       |
| `mutationOptimizedKernel`        | Mutación en CUDA optimizada.                                   |
| `bestFeasibleWarpKernel`         | Búsqueda del mejor individuo factible usando reducción en GPU. |

---

## Optimización con Warp Shuffle

La versión `cuda_optimizada` utiliza operaciones a nivel de warp mediante:

```cpp
__shfl_down_sync
```

Esto permite reducir valores dentro de un warp sin depender de memoria compartida en cada paso.

Se utiliza para reducir:

* Valor total.
* Peso total.
* Volumen total.
* Violaciones de incompatibilidad.
* Dependencias incumplidas.
* Mejores candidatos factibles.

Cuando se deben combinar resultados entre distintos warps, se almacenan parciales en memoria compartida y luego se realiza una segunda reducción.

---

## Estructura del proyecto

```text
actividad_mochila_cuda/
|-- src/
|   |-- main.cu
|   |-- genetic_algorithm_cpu.cpp
|   |-- genetic_algorithm_cpu.hpp
|   |-- genetic_algorithm_cuda.cu
|   |-- genetic_algorithm_cuda.cuh
|   |-- fitness_cuda.cu
|   |-- fitness_cuda.cuh
|   |-- instance_loader.cpp
|   |-- instance_loader.hpp
|
|-- data/
|   |-- small/
|   |-- medium/
|   |-- large/
|
|-- results/
|   |-- resultados.csv
|
|-- report/
|   |-- informe.pdf
|
|-- presentation/
|   |-- presentacion.pptx
|
|-- scripts/
|   |-- run_experiments.sh
|
|-- README.md
|-- Makefile
|-- CMakeLists.txt
|-- compilar.sh
|-- ejecutar_demo.sh
|-- run_all.sh
```

---

## Compilación

### Compilación directa

```bash
nvcc -O3 -std=c++17 src/main.cu src/genetic_algorithm_cuda.cu src/fitness_cuda.cu src/genetic_algorithm_cpu.cpp src/instance_loader.cpp -o mochila_ga_cuda
```

### Compilación con script

```bash
chmod +x compilar.sh
bash compilar.sh
```

### Compilación con Makefile

```bash
make
```

### Compilación con CMake

```bash
mkdir -p build
cd build
cmake ..
make
```

---

## Ejecución

### Ejecución CPU

```bash
./mochila_ga_cuda --instance data/small --variant cpu --population 1024 --generations 300 --block 256 --seed 42 --output results/resultados.csv
```

### Ejecución CUDA básica

```bash
./mochila_ga_cuda --instance data/small --variant cuda_basica --population 1024 --generations 300 --block 256 --seed 42 --output results/resultados.csv
```

### Ejecución CUDA optimizada

```bash
./mochila_ga_cuda --instance data/small --variant cuda_optimizada --population 1024 --generations 300 --block 256 --seed 42 --output results/resultados.csv
```

### Demo

```bash
bash ejecutar_demo.sh
```

### Experimentos completos

```bash
RUN_MODE=full bash run_all.sh
```

En servidor con SLURM:

```bash
sbatch run_all.sh
```

---

## Parámetros de ejecución

| Parámetro       | Descripción             | Ejemplo                                 |
| --------------- | ----------------------- | --------------------------------------- |
| `--instance`    | Carpeta de la instancia | `data/small`                            |
| `--variant`     | Variante del algoritmo  | `cpu`, `cuda_basica`, `cuda_optimizada` |
| `--population`  | Tamaño de población     | `1024`                                  |
| `--generations` | Número de generaciones  | `300`                                   |
| `--block`       | Threads por bloque CUDA | `256`                                   |
| `--seed`        | Semilla reproducible    | `42`                                    |
| `--output`      | Archivo CSV de salida   | `results/resultados.csv`                |

---

## Parámetros genéticos por defecto

| Parámetro                   |                         Valor |
| --------------------------- | ----------------------------: |
| Tamaño de torneo            |                          `15` |
| Probabilidad de cruzamiento |                        `0.85` |
| Probabilidad de mutación    |          `0.15` por individuo |
| Criterio de término         | Número máximo de generaciones |

---

## Instancias

El proyecto considera tres tamaños de instancia:

| Instancia | Cantidad de ítems | Uso                                 |
| --------- | ----------------: | ----------------------------------- |
| `small`   |               100 | Verificación funcional y depuración |
| `medium`  |             1.000 | Comparación de rendimiento          |
| `large`   |            10.000 | Evaluación de paralelismo en GPU    |

---

## Resultados experimentales

Los resultados se guardan en formato CSV en:

```text
results/resultados.csv
```

Columnas principales:

```text
variante,
instancia,
n_items,
poblacion,
generaciones_configuradas,
generaciones_usadas,
block_size,
semilla,
tiempo_total_ms,
tiempo_kernel_ms,
tiempo_transferencias_ms,
mejor_valor,
mejor_fitness,
mejor_peso,
mejor_volumen,
exceso_peso,
exceso_volumen,
violaciones_categoria,
incompatibilidades_violadas,
dependencias_incumplidas,
porcentaje_factibles,
es_factible
```

Estas columnas permiten analizar:

* Tiempo total promedio.
* Desviación estándar del tiempo.
* Tiempo de kernels CUDA.
* Tiempo de transferencias Host-Device y Device-Host.
* Mejor valor factible.
* Mejor fitness.
* Porcentaje de soluciones factibles.
* Speed-up respecto a CPU.
* Comparación entre CUDA básica y CUDA optimizada.
* Efecto del tamaño de bloque.
* Efecto del tamaño de población.
* Calidad de solución versus tiempo.

---

## Reproducibilidad

Cada ejecución utiliza una semilla definida por parámetro:

```bash
--seed 42
```

Esto permite repetir experimentos con la misma configuración y comparar resultados entre variantes.

---

## Hardware utilizado en las pruebas

Las ejecuciones CUDA fueron realizadas en un servidor con GPU NVIDIA.

| Componente    | Descripción             |
| ------------- | ----------------------- |
| GPU           | NVIDIA GeForce RTX 4090 |
| Memoria GPU   | 24 GB aprox.            |
| Driver NVIDIA | 535.309.01              |
| CUDA runtime  | 12.2                    |
| NVCC          | 12.5 / V12.5.82         |
| Ejecución     | SLURM mediante `sbatch` |

---

## Notas de implementación

* La población se representa como un arreglo lineal para facilitar el acceso en GPU.
* Las restricciones duras se verifican para asegurar factibilidad final.
* Las categorías se tratan como restricciones blandas penalizadas.
* La versión CUDA básica usa kernels simples para paralelizar las etapas principales.
* La versión CUDA optimizada usa reducciones, Warp Shuffle y memoria compartida para mejorar el tiempo de kernel.
* El tamaño de bloque recomendado para `cuda_optimizada` es múltiplo de 32.
* Valores utilizados en experimentos: `128`, `256`, `512` y `1024`.

---

## Ejemplo de ejecución recomendada

```bash
./mochila_ga_cuda \
  --instance data/medium \
  --variant cuda_optimizada \
  --population 4096 \
  --generations 300 \
  --block 256 \
  --seed 42 \
  --output results/resultados.csv
```

---

## Limpieza de compilación

Si se utiliza Makefile:

```bash
make clean
```

Si se utiliza CMake:

```bash
rm -rf build
```

---

## Entregables

El proyecto incluye:

* Código fuente en C++ y CUDA C++.
* README con instrucciones de compilación y ejecución.
* Instancias small, medium y large.
* Resultados experimentales en CSV.
* Informe técnico en PDF.
* Presentación utilizada en la defensa.

```
```
