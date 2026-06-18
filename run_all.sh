#!/bin/bash -l
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --job-name=grupo3_cuda
#SBATCH --no-requeue
#SBATCH --output=log.%x.%j

set -euo pipefail

# ============================================================
# run_all.sh - Compilacion + ejecucion reproducible completa
# Proyecto: Mochila extendida con Algoritmo Genetico CUDA
# ============================================================
# Uso en Slurm:
#   sbatch run_all.sh
#
# Uso directo:
#   bash run_all.sh
#
# Variables opcionales:
#   RUN_MODE=demo bash run_all.sh   -> pocas ejecuciones para validar rapido
#   RUN_MODE=full bash run_all.sh   -> small/medium/large, CPU + CUDA, poblaciones y 10 semillas
# ============================================================

PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$PROJECT_DIR"

RUN_MODE="${RUN_MODE:-full}"
EXECUTABLE="./build/test_01"
OUTPUT_CSV="results/resultados.csv"
BLOCK_DEFAULT=256

# Generaciones por instancia. Se pueden ajustar si el servidor tiene poco tiempo.
GEN_SMALL=80
GEN_MEDIUM=80
GEN_LARGE=50

# Configuraciones exigidas/defendibles para el diseno experimental.
VARIANTS=(cpu cuda_basica cuda_optimizada)
INSTANCES=(small medium large)
POPULATIONS=(1024 4096 16384)
SEEDS=(1 2 3 4 5 6 7 8 9 10)

# Bloques para evaluar efecto del block size en CUDA optimizada.
BLOCK_SIZES=(128 256 512 1024)

get_generations() {
    case "$1" in
        small)  echo "$GEN_SMALL" ;;
        medium) echo "$GEN_MEDIUM" ;;
        large)  echo "$GEN_LARGE" ;;
        *) echo "80" ;;
    esac
}

run_case() {
    local instance="$1"
    local variant="$2"
    local population="$3"
    local generations="$4"
    local block="$5"
    local seed="$6"

    echo ""
    echo "------------------------------------------------------------"
    echo "Ejecutando: instance=${instance} variant=${variant} population=${population} generations=${generations} block=${block} seed=${seed}"
    echo "------------------------------------------------------------"

    "$EXECUTABLE" \
        --instance "data/${instance}" \
        --variant "${variant}" \
        --population "${population}" \
        --generations "${generations}" \
        --block "${block}" \
        --seed "${seed}" \
        --output "${OUTPUT_CSV}"
}

echo "===================================="
echo "Grupo 3 - Ejecucion proyecto CUDA"
echo "Usuario: $(whoami)"
echo "Fecha: $(date)"
echo "Nodo: $(hostname)"
echo "Directorio proyecto: $(pwd)"
echo "Modo: ${RUN_MODE}"
echo "===================================="

# Cargar entorno CUDA del servidor.
# Si el servidor usa modulos, descomentar/ajustar una linea como:
# module load cuda/12.2
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}

echo ""
echo "Verificando GPU:"
nvidia-smi

echo ""
echo "Verificando compilador CUDA:"
nvcc --version

echo ""
echo "Limpiando build anterior..."
rm -rf build
mkdir -p build

echo ""
echo "Configurando proyecto con CMake..."
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release

echo ""
echo "Compilando proyecto completo..."
cmake --build build --target test_01 -j "${SLURM_CPUS_PER_TASK:-8}"

echo ""
echo "Preparando carpeta de resultados..."
mkdir -p results
rm -f "${OUTPUT_CSV}"

if [[ "${RUN_MODE}" == "demo" ]]; then
    echo ""
    echo "Modo demo: valida compilacion y ejecucion en small, medium y large."
    run_case small  cpu              512  30 "$BLOCK_DEFAULT" 41
    run_case small  cuda_basica      512  30 "$BLOCK_DEFAULT" 42
    run_case small  cuda_optimizada  512  30 "$BLOCK_DEFAULT" 42
    run_case medium cpu             1024  30 "$BLOCK_DEFAULT" 43
    run_case medium cuda_basica     1024  30 "$BLOCK_DEFAULT" 43
    run_case medium cuda_optimizada 1024  30 "$BLOCK_DEFAULT" 43
    run_case large  cpu             1024  20 "$BLOCK_DEFAULT" 44
    run_case large  cuda_basica     1024  20 "$BLOCK_DEFAULT" 44
    run_case large  cuda_optimizada 1024  20 "$BLOCK_DEFAULT" 44
else
    echo ""
    echo "Modo full: ejecuta small/medium/large, CPU + CUDA basica + CUDA optimizada, 3 poblaciones y 10 semillas."

    for instance in "${INSTANCES[@]}"; do
        generations="$(get_generations "$instance")"
        for population in "${POPULATIONS[@]}"; do
            for variant in "${VARIANTS[@]}"; do
                for seed in "${SEEDS[@]}"; do
                    run_case "$instance" "$variant" "$population" "$generations" "$BLOCK_DEFAULT" "$seed"
                done
            done
        done
    done

    echo ""
    echo "Experimento adicional: efecto del tamano de bloque en CUDA optimizada."
    echo "Se usa poblacion 4096 y semillas 1..10 para small, medium y large."
    for instance in "${INSTANCES[@]}"; do
        generations="$(get_generations "$instance")"
        for block in "${BLOCK_SIZES[@]}"; do
            for seed in "${SEEDS[@]}"; do
                run_case "$instance" cuda_optimizada 4096 "$generations" "$block" "$seed"
            done
        done
    done
fi

echo ""
echo "Contenido generado en ${OUTPUT_CSV}:"
cat "${OUTPUT_CSV}"

echo ""
echo "Resumen de cantidad de ejecuciones registradas:"
# Resta 1 por la cabecera.
lineas=$(wc -l < "${OUTPUT_CSV}")
echo "Filas totales incluyendo cabecera: ${lineas}"
echo "Ejecuciones registradas: $((lineas - 1))"

echo ""
echo "Ejecucion finalizada correctamente."
