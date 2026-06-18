#!/bin/bash
set -e
module load cuda 2>/dev/null || true
nvcc -O3 -std=c++17 src/main.cu src/genetic_algorithm_cuda.cu src/fitness_cuda.cu src/genetic_algorithm_cpu.cpp src/instance_loader.cpp -o mochila_ga_cuda
echo "Compilacion finalizada: ./mochila_ga_cuda"
