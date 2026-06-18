#!/bin/bash
set -e
mkdir -p results
rm -f results/resultados.csv
if [ ! -x ./mochila_ga_cuda ]; then
  echo "Compilando..."
  bash compilar.sh
fi
for inst in small medium large; do
  for variant in cuda_basica cuda_optimizada; do
    for block in 128 256 512; do
      for seed in 1 2 3; do
        pop=1024
        gen=150
        if [ "$inst" = "medium" ]; then pop=2048; gen=150; fi
        if [ "$inst" = "large" ]; then pop=4096; gen=100; fi
        ./mochila_ga_cuda --instance data/$inst --variant $variant --population $pop --generations $gen --block $block --seed $seed --output results/resultados.csv
      done
    done
  done
done
echo "Experimentos terminados. Revisar results/resultados.csv"
