NVCC ?= nvcc
CXXFLAGS ?= -O3 -std=c++17
ARCH ?=
TARGET = mochila_ga_cuda
SRC = src/main.cu src/genetic_algorithm_cuda.cu src/fitness_cuda.cu src/genetic_algorithm_cpu.cpp src/instance_loader.cpp

all: $(TARGET)

$(TARGET): $(SRC)
	$(NVCC) $(CXXFLAGS) $(ARCH) $(SRC) -o $(TARGET)

clean:
	rm -f $(TARGET)
	rm -f results/resultados.csv

.PHONY: all clean
