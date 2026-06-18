#pragma once
#include "instance_loader.hpp"
#include "genetic_algorithm_cpu.hpp"
#include <vector>

struct CudaInstanceData {
    int* d_valores = nullptr;
    int* d_pesos = nullptr;
    int* d_volumenes = nullptr;
    int* d_categorias = nullptr;
    int* d_cat_ids = nullptr;
    int* d_cat_min = nullptr;
    int* d_cat_max = nullptr;
    int* d_incomp_a = nullptr;
    int* d_incomp_b = nullptr;
    int* d_dep_item = nullptr;
    int* d_dep_req = nullptr;
    int n = 0;
    int n_cat = 0;
    int n_incomp = 0;
    int n_dep = 0;
    long long W = 0;
    long long V = 0;
    long long total_valor = 1;
    int max_cat_viol = 1;
};

void subirInstanciaCUDA(const ProblemInstance& inst, CudaInstanceData& d);
void liberarInstanciaCUDA(CudaInstanceData& d);

void evaluarFitnessCudaBasica(const CudaInstanceData& d,
                              const unsigned char* d_poblacion,
                              int pop_size,
                              int block_size,
                              std::vector<IndividualMetrics>& metricas,
                              double& kernel_ms,
                              double& transfer_ms);

void evaluarFitnessCudaOptimizada(const CudaInstanceData& d,
                                  const unsigned char* d_poblacion,
                                  int pop_size,
                                  int block_size,
                                  std::vector<IndividualMetrics>& metricas,
                                  double& kernel_ms,
                                  double& transfer_ms,
                                  int* best_idx_gpu = nullptr,
                                  std::vector<int>* padres_out = nullptr,
                                  unsigned int seed = 0,
                                  int generation = 0,
                                  int torneo_k = 15);
