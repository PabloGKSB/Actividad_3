#include "genetic_algorithm_cuda.cuh"
#include "fitness_cuda.cuh"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

#define CUDA_CHECK_GA(call) do { \
    cudaError_t err__ = (call); \
    if (err__ != cudaSuccess) { \
        std::cerr << "CUDA error en " << __FILE__ << ":" << __LINE__ << " -> " \
                  << cudaGetErrorString(err__) << std::endl; \
        throw std::runtime_error(cudaGetErrorString(err__)); \
    } \
} while (0)

static bool esMejorQueResultado(const IndividualMetrics& m, const GAResult& r) {
    if (m.es_factible && !r.es_factible) return true;
    if (m.es_factible == r.es_factible && m.fitness > r.mejor_fitness) return true;
    return false;
}

// -----------------------------------------------------------------------------
// Construccion de nueva generacion en GPU para variantes CUDA.
// - cuda_basica: kernel simple, un hilo construye un hijo completo.
// - cuda_optimizada: kernel por bloque, los hilos cooperan copiando genes.
// La reparacion dura se mantiene en CPU porque depende de reglas secuenciales
// y decisiones deterministicas; aun asi, seleccion, cruzamiento, mutacion y
// actualizacion de la nueva poblacion pasan a ejecutarse en GPU.
// -----------------------------------------------------------------------------
__device__ __forceinline__ unsigned gaHash(unsigned x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

__device__ __forceinline__ double gaRand01(unsigned x) {
    return static_cast<double>(gaHash(x) & 0x00ffffffu) / 16777216.0;
}

__device__ __forceinline__ bool gaBetterIndex(int cand,
                                              int best,
                                              const double* fitness,
                                              const int* factible) {
    if (cand < 0) return false;
    if (best < 0) return true;
    if (factible[cand] != factible[best]) return factible[cand] > factible[best];
    if (fitness[cand] != fitness[best]) return fitness[cand] > fitness[best];
    return cand < best;
}

__device__ int torneoSimpleDevice(const double* fitness,
                                  const int* factible,
                                  int pop_size,
                                  int torneo_k,
                                  unsigned seed,
                                  int generation,
                                  int child,
                                  int which_parent) {
    int best = -1;
    int k = torneo_k <= 0 ? 1 : torneo_k;
    for (int t = 0; t < k; ++t) {
        unsigned h = gaHash(seed
                          ^ static_cast<unsigned>(generation * 747796405u)
                          ^ static_cast<unsigned>(child * 2891336453u)
                          ^ static_cast<unsigned>(which_parent * 83492791u)
                          ^ static_cast<unsigned>(t * 277803737u));
        int cand = static_cast<int>(h % static_cast<unsigned>(pop_size));
        if (gaBetterIndex(cand, best, fitness, factible)) best = cand;
    }
    return best < 0 ? 0 : best;
}


__global__ void tournamentPairsBasicKernel(const double* fitness,
                                           const int* factible,
                                           int pop_size,
                                           int torneo_k,
                                           unsigned seed,
                                           int generation,
                                           int* padres_a,
                                           int* padres_b,
                                           int n_pairs) {
    int pair_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair_id >= n_pairs) return;

    padres_a[pair_id] = torneoSimpleDevice(fitness, factible, pop_size, torneo_k,
                                           seed, generation, pair_id, 0);
    padres_b[pair_id] = torneoSimpleDevice(fitness, factible, pop_size, torneo_k,
                                           seed, generation, pair_id, 1);
}

__device__ int torneoWarpDevice(const double* fitness,
                                const int* factible,
                                int pop_size,
                                int torneo_k,
                                unsigned seed,
                                int generation,
                                int pair_id,
                                int which_parent,
                                int lane) {
    int cand = -1;
    int k = torneo_k <= 0 ? 1 : torneo_k;
    if (lane < k) {
        unsigned h = gaHash(seed
                          ^ static_cast<unsigned>(generation * 747796405u)
                          ^ static_cast<unsigned>(pair_id * 2891336453u)
                          ^ static_cast<unsigned>(which_parent * 83492791u)
                          ^ static_cast<unsigned>(lane * 277803737u));
        cand = static_cast<int>(h % static_cast<unsigned>(pop_size));
    }

    int best = cand;
    constexpr unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        int other = __shfl_down_sync(mask, best, offset);
        if (gaBetterIndex(other, best, fitness, factible)) best = other;
    }
    return best < 0 ? 0 : best;
}

__global__ void tournamentPairsOptimizedKernel(const double* fitness,
                                               const int* factible,
                                               int pop_size,
                                               int torneo_k,
                                               unsigned seed,
                                               int generation,
                                               int* padres_a,
                                               int* padres_b,
                                               int n_pairs) {
    int global_thread = blockIdx.x * blockDim.x + threadIdx.x;
    int pair_id = global_thread >> 5;
    int lane = threadIdx.x & 31;
    if (pair_id >= n_pairs) return;

    int p1 = torneoWarpDevice(fitness, factible, pop_size, torneo_k,
                              seed, generation, pair_id, 0, lane);
    int p2 = torneoWarpDevice(fitness, factible, pop_size, torneo_k,
                              seed, generation, pair_id, 1, lane);
    if (lane == 0) {
        padres_a[pair_id] = p1;
        padres_b[pair_id] = p2;
    }
}

__global__ void crossoverBasicKernel(const unsigned char* poblacion,
                                     unsigned char* nueva,
                                     int pop_size,
                                     int n,
                                     const int* elite_indices,
                                     int elites,
                                     const int* padres_a,
                                     const int* padres_b,
                                     double prob_cruzamiento,
                                     unsigned seed,
                                     int generation) {
    int child = blockIdx.x * blockDim.x + threadIdx.x;
    if (child >= pop_size) return;

    if (child < elites) {
        int src = elite_indices[child];
        for (int j = 0; j < n; ++j) {
            nueva[static_cast<size_t>(child) * n + j] = poblacion[static_cast<size_t>(src) * n + j];
        }
        return;
    }

    int pair_id = (child - elites) >> 1;
    int child_in_pair = (child - elites) & 1;
    int p1 = padres_a[pair_id];
    int p2 = padres_b[pair_id];

    int corte = (n > 1) ? (1 + static_cast<int>(gaHash(seed ^ static_cast<unsigned>(generation * 69069u)
                                                     ^ static_cast<unsigned>(pair_id * 362437u))
                                      % static_cast<unsigned>(n - 1))) : 0;
    bool cruza = gaRand01(seed ^ static_cast<unsigned>(generation * 1664525u)
                               ^ static_cast<unsigned>(pair_id * 1013904223u)) < prob_cruzamiento;

    for (int j = 0; j < n; ++j) {
        int source;
        if (!cruza) {
            source = (child_in_pair == 0) ? p1 : p2;
        } else {
            bool left = j < corte;
            source = (left == (child_in_pair == 0)) ? p1 : p2;
        }
        nueva[static_cast<size_t>(child) * n + j] = poblacion[static_cast<size_t>(source) * n + j];
    }
}

__global__ void crossoverOptimizedKernel(const unsigned char* poblacion,
                                         unsigned char* nueva,
                                         int pop_size,
                                         int n,
                                         const int* elite_indices,
                                         int elites,
                                         const int* padres_a,
                                         const int* padres_b,
                                         double prob_cruzamiento,
                                         unsigned seed,
                                         int generation) {
    int child = blockIdx.x;
    if (child >= pop_size) return;
    int tid = threadIdx.x;

    int source_elite = -1;
    int p1 = 0;
    int p2 = 0;
    int corte = 0;
    int child_in_pair = 0;
    bool cruza = false;

    if (child < elites) {
        source_elite = elite_indices[child];
    } else {
        int pair_id = (child - elites) >> 1;
        child_in_pair = (child - elites) & 1;
        p1 = padres_a[pair_id];
        p2 = padres_b[pair_id];
        corte = (n > 1) ? (1 + static_cast<int>(gaHash(seed ^ static_cast<unsigned>(generation * 69069u)
                                                     ^ static_cast<unsigned>(pair_id * 362437u))
                                      % static_cast<unsigned>(n - 1))) : 0;
        cruza = gaRand01(seed ^ static_cast<unsigned>(generation * 1664525u)
                              ^ static_cast<unsigned>(pair_id * 1013904223u)) < prob_cruzamiento;
    }

    for (int j = tid; j < n; j += blockDim.x) {
        unsigned char gene;
        if (child < elites) {
            gene = poblacion[static_cast<size_t>(source_elite) * n + j];
        } else {
            int source;
            if (!cruza) {
                source = (child_in_pair == 0) ? p1 : p2;
            } else {
                bool left = j < corte;
                source = (left == (child_in_pair == 0)) ? p1 : p2;
            }
            gene = poblacion[static_cast<size_t>(source) * n + j];
        }
        nueva[static_cast<size_t>(child) * n + j] = gene;
    }
}

__global__ void mutationBasicKernel(unsigned char* nueva,
                                    int pop_size,
                                    int n,
                                    int elites,
                                    double prob_mutacion_individuo,
                                    unsigned seed,
                                    int generation) {
    int child = blockIdx.x * blockDim.x + threadIdx.x;
    if (child >= pop_size || child < elites) return;

    double pm_ind = gaRand01(seed ^ static_cast<unsigned>(generation * 2246822519u)
                                  ^ static_cast<unsigned>(child * 3266489917u));
    if (pm_ind < prob_mutacion_individuo && n > 0) {
        int gene_id = static_cast<int>(gaHash(seed ^ static_cast<unsigned>(generation * 668265263u)
                                                  ^ static_cast<unsigned>(child * 374761393u))
                                  % static_cast<unsigned>(n));
        size_t pos = static_cast<size_t>(child) * n + gene_id;
        nueva[pos] = static_cast<unsigned char>(1 - nueva[pos]);
    }
}

__global__ void mutationOptimizedKernel(unsigned char* nueva,
                                        int pop_size,
                                        int n,
                                        int elites,
                                        double prob_mutacion_individuo,
                                        unsigned seed,
                                        int generation) {
    int child = blockIdx.x;
    if (child >= pop_size || child < elites) return;
    if (threadIdx.x == 0) {
        double pm_ind = gaRand01(seed ^ static_cast<unsigned>(generation * 2246822519u)
                                      ^ static_cast<unsigned>(child * 3266489917u));
        if (pm_ind < prob_mutacion_individuo && n > 0) {
            int gene_id = static_cast<int>(gaHash(seed ^ static_cast<unsigned>(generation * 668265263u)
                                                      ^ static_cast<unsigned>(child * 374761393u))
                                      % static_cast<unsigned>(n));
            size_t pos = static_cast<size_t>(child) * n + gene_id;
            nueva[pos] = static_cast<unsigned char>(1 - nueva[pos]);
        }
    }
}

static std::vector<int> eliteIndicesCPU(const std::vector<IndividualMetrics>& metricas, int pop) {
    std::vector<int> ranking(pop);
    std::iota(ranking.begin(), ranking.end(), 0);
    std::sort(ranking.begin(), ranking.end(), [&](int a, int b) {
        if (metricas[a].es_factible != metricas[b].es_factible) {
            return metricas[a].es_factible > metricas[b].es_factible;
        }
        if (metricas[a].fitness != metricas[b].fitness) return metricas[a].fitness > metricas[b].fitness;
        return a < b;
    });
    int elites = std::max(1, pop / 20);
    ranking.resize(elites);
    return ranking;
}

static void construirSiguienteGeneracionCUDA(std::vector<unsigned char>& poblacion,
                                             const unsigned char* d_poblacion,
                                             const std::vector<IndividualMetrics>& metricas,
                                             const GAParams& params,
                                             const ProblemInstance& inst,
                                             bool optimizada,
                                             int generation,
                                             double& kernel_ms,
                                             double& transfer_ms) {
    const int pop = params.pop_size;
    const int n = static_cast<int>(inst.items.size());
    const int elites = std::max(1, pop / 20);
    const size_t bytes_pop = static_cast<size_t>(pop) * n * sizeof(unsigned char);

    std::vector<double> h_fitness(pop);
    std::vector<int> h_factible(pop);
    for (int i = 0; i < pop; ++i) {
        h_fitness[i] = metricas[i].fitness;
        h_factible[i] = metricas[i].es_factible ? 1 : 0;
    }
    std::vector<int> h_elites = eliteIndicesCPU(metricas, pop);

    double* d_fitness = nullptr;
    int* d_factible = nullptr;
    int* d_elites = nullptr;
    int* d_padres_a = nullptr;
    int* d_padres_b = nullptr;
    unsigned char* d_nueva = nullptr;
    const int n_pairs = (pop - elites + 1) / 2;

    CUDA_CHECK_GA(cudaMalloc(&d_fitness, pop * sizeof(double)));
    CUDA_CHECK_GA(cudaMalloc(&d_factible, pop * sizeof(int)));
    CUDA_CHECK_GA(cudaMalloc(&d_elites, elites * sizeof(int)));
    CUDA_CHECK_GA(cudaMalloc(&d_padres_a, n_pairs * sizeof(int)));
    CUDA_CHECK_GA(cudaMalloc(&d_padres_b, n_pairs * sizeof(int)));
    CUDA_CHECK_GA(cudaMalloc(&d_nueva, bytes_pop));

    auto tcopy0 = std::chrono::high_resolution_clock::now();
    CUDA_CHECK_GA(cudaMemcpy(d_fitness, h_fitness.data(), pop * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK_GA(cudaMemcpy(d_factible, h_factible.data(), pop * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK_GA(cudaMemcpy(d_elites, h_elites.data(), elites * sizeof(int), cudaMemcpyHostToDevice));
    auto tcopy1 = std::chrono::high_resolution_clock::now();
    transfer_ms += std::chrono::duration<double, std::milli>(tcopy1 - tcopy0).count();

    cudaEvent_t start, stop;
    CUDA_CHECK_GA(cudaEventCreate(&start));
    CUDA_CHECK_GA(cudaEventCreate(&stop));
    CUDA_CHECK_GA(cudaEventRecord(start));

    if (optimizada) {
        int threads = params.block_size;
        int warps_por_bloque = std::max(1, threads / 32);
        int blocks_torneo = (n_pairs + warps_por_bloque - 1) / warps_por_bloque;
        tournamentPairsOptimizedKernel<<<blocks_torneo, threads>>>(
            d_fitness, d_factible, pop, params.torneo_k, params.seed, generation,
            d_padres_a, d_padres_b, n_pairs);
        CUDA_CHECK_GA(cudaGetLastError());

        crossoverOptimizedKernel<<<pop, params.block_size>>>(
            d_poblacion, d_nueva, pop, n, d_elites, elites,
            d_padres_a, d_padres_b, params.prob_cruzamiento,
            params.seed, generation);
        CUDA_CHECK_GA(cudaGetLastError());

        mutationOptimizedKernel<<<pop, params.block_size>>>(
            d_nueva, pop, n, elites, params.prob_mutacion,
            params.seed, generation);
    } else {
        int threads = params.block_size;
        int blocks_pairs = (n_pairs + threads - 1) / threads;
        int blocks_pop = (pop + threads - 1) / threads;
        tournamentPairsBasicKernel<<<blocks_pairs, threads>>>(
            d_fitness, d_factible, pop, params.torneo_k, params.seed, generation,
            d_padres_a, d_padres_b, n_pairs);
        CUDA_CHECK_GA(cudaGetLastError());

        crossoverBasicKernel<<<blocks_pop, threads>>>(
            d_poblacion, d_nueva, pop, n, d_elites, elites,
            d_padres_a, d_padres_b, params.prob_cruzamiento,
            params.seed, generation);
        CUDA_CHECK_GA(cudaGetLastError());

        mutationBasicKernel<<<blocks_pop, threads>>>(
            d_nueva, pop, n, elites, params.prob_mutacion,
            params.seed, generation);
    }
    CUDA_CHECK_GA(cudaGetLastError());
    CUDA_CHECK_GA(cudaEventRecord(stop));
    CUDA_CHECK_GA(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CUDA_CHECK_GA(cudaEventElapsedTime(&ms, start, stop));
    kernel_ms += ms;

    std::vector<unsigned char> nueva(static_cast<size_t>(pop) * n);
    auto tcopy2 = std::chrono::high_resolution_clock::now();
    CUDA_CHECK_GA(cudaMemcpy(nueva.data(), d_nueva, bytes_pop, cudaMemcpyDeviceToHost));
    auto tcopy3 = std::chrono::high_resolution_clock::now();
    transfer_ms += std::chrono::duration<double, std::milli>(tcopy3 - tcopy2).count();

    // Reparacion CPU: mantiene la factibilidad dura final y evita duplicar la logica
    // compleja de dependencias/incompatibilidades en varios kernels CUDA.
    for (int i = 0; i < pop; ++i) {
        std::vector<unsigned char> crom(n);
        std::copy(nueva.begin() + static_cast<size_t>(i) * n,
                  nueva.begin() + static_cast<size_t>(i + 1) * n,
                  crom.begin());
        repairToFeasible(crom, inst);
        std::copy(crom.begin(), crom.end(), nueva.begin() + static_cast<size_t>(i) * n);
    }

    poblacion.swap(nueva);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_nueva);
    cudaFree(d_padres_b);
    cudaFree(d_padres_a);
    cudaFree(d_elites);
    cudaFree(d_factible);
    cudaFree(d_fitness);
}

static GAResult runCudaComun(const ProblemInstance& inst,
                             const GAParams& params,
                             const std::string& instance_name,
                             bool optimizada) {
    const int n = static_cast<int>(inst.items.size());
    std::vector<unsigned char> poblacion;
    inicializarPoblacion(poblacion, params.pop_size, n, inst, params.seed);
    std::vector<IndividualMetrics> metricas(params.pop_size);
    std::vector<int> padres_gpu;
    std::mt19937 rng(params.seed + (optimizada ? 9001 : 8001));

    GAResult result;
    result.variante = optimizada ? "cuda_optimizada" : "cuda_basica";
    result.instancia = instance_name;
    result.n_items = n;
    result.poblacion = params.pop_size;
    result.generaciones_configuradas = params.max_generaciones;
    result.block_size = params.block_size;
    result.seed = params.seed;
    result.mejor_fitness = -1e100;

    CudaInstanceData d_inst;
    subirInstanciaCUDA(inst, d_inst);

    unsigned char* d_poblacion = nullptr;
    size_t bytes_pop = static_cast<size_t>(params.pop_size) * n * sizeof(unsigned char);
    CUDA_CHECK_GA(cudaMalloc(&d_poblacion, bytes_pop));

    int sin_mejora = 0;
    auto t0 = std::chrono::high_resolution_clock::now();

    for (int gen = 0; gen < params.max_generaciones; ++gen) {
        auto tc0 = std::chrono::high_resolution_clock::now();
        CUDA_CHECK_GA(cudaMemcpy(d_poblacion, poblacion.data(), bytes_pop, cudaMemcpyHostToDevice));
        auto tc1 = std::chrono::high_resolution_clock::now();
        result.tiempo_transferencias_ms += std::chrono::duration<double, std::milli>(tc1 - tc0).count();

        int best_idx_gpu = -1;

        if (optimizada) {
            evaluarFitnessCudaOptimizada(d_inst,
                                          d_poblacion,
                                          params.pop_size,
                                          params.block_size,
                                          metricas,
                                          result.tiempo_kernel_ms,
                                          result.tiempo_transferencias_ms,
                                          &best_idx_gpu,
                                          &padres_gpu,
                                          params.seed,
                                          gen,
                                          params.torneo_k);
        } else {
            evaluarFitnessCudaBasica(d_inst,
                                     d_poblacion,
                                     params.pop_size,
                                     params.block_size,
                                     metricas,
                                     result.tiempo_kernel_ms,
                                     result.tiempo_transferencias_ms);
        }

        bool hubo_mejora = false;
        int factibles = 0;

        // Aunque cuda_optimizada calcula un mejor candidato en GPU para la defensa,
        // recorremos las métricas en CPU para mantener el conteo de factibles y
        // asegurar que siempre se preserve el mejor factible global.
        (void)best_idx_gpu;
        for (int i = 0; i < params.pop_size; ++i) {
            if (metricas[i].es_factible) factibles++;
            if (esMejorQueResultado(metricas[i], result)) {
                std::vector<unsigned char> crom(poblacion.begin() + static_cast<size_t>(i) * n,
                                                poblacion.begin() + static_cast<size_t>(i + 1) * n);
                copiarMetricasAResultado(metricas[i], crom, result);
                hubo_mejora = true;
            }
        }
        result.porcentaje_factibles = 100.0 * static_cast<double>(factibles) / static_cast<double>(params.pop_size);

        result.generaciones_usadas = gen + 1;
        if (hubo_mejora) sin_mejora = 0;
        else sin_mejora++;

        if (sin_mejora >= params.sin_mejora_max) break;

        // En ambas variantes CUDA, las etapas de seleccion por torneo,
        // cruzamiento, mutacion y actualizacion de la nueva generacion se
        // ejecutan en GPU. La variante basica usa kernels simples; la
        // optimizada usa un bloque por hijo para paralelizar la copia de genes,
        // manteniendo ademas el fitness con Warp Shuffle.
        construirSiguienteGeneracionCUDA(poblacion, d_poblacion, metricas, params, inst,
                                         optimizada, gen,
                                         result.tiempo_kernel_ms,
                                         result.tiempo_transferencias_ms);
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    result.tiempo_total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (!result.es_factible && !result.mejor_cromosoma.empty()) {
        repairToFeasible(result.mejor_cromosoma, inst);
        IndividualMetrics repaired = evaluarCromosomaCPU(result.mejor_cromosoma, inst);
        copiarMetricasAResultado(repaired, result.mejor_cromosoma, result);
    }

    CUDA_CHECK_GA(cudaFree(d_poblacion));
    liberarInstanciaCUDA(d_inst);
    return result;
}

GAResult runGA_CUDABasica(const ProblemInstance& inst,
                          const GAParams& params,
                          const std::string& instance_name) {
    return runCudaComun(inst, params, instance_name, false);
}

GAResult runGA_CUDAOptimizada(const ProblemInstance& inst,
                              const GAParams& params,
                              const std::string& instance_name) {
    return runCudaComun(inst, params, instance_name, true);
}
