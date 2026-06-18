#include "fitness_cuda.cuh"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <vector>

#define CUDA_CHECK(call) do { \
    cudaError_t err__ = (call); \
    if (err__ != cudaSuccess) { \
        std::cerr << "CUDA error en " << __FILE__ << ":" << __LINE__ << " -> " \
                  << cudaGetErrorString(err__) << std::endl; \
        throw std::runtime_error(cudaGetErrorString(err__)); \
    } \
} while (0)

struct DeviceMetrics {
    double fitness;
    int valor_total;
    long long peso_total;
    long long volumen_total;
    long long exceso_peso;
    long long exceso_volumen;
    int violaciones_categoria;
    int incompatibilidades_violadas;
    int dependencias_incumplidas;
    int es_factible;
};

struct DeviceBestCandidate {
    double fitness;
    int idx;
    int es_factible;
};

static DeviceBestCandidate invalidCandidateHost() {
    DeviceBestCandidate c;
    c.fitness = -1.0e300;
    c.idx = -1;
    c.es_factible = 0;
    return c;
}

static bool betterCandidateHost(const DeviceBestCandidate& a,
                                const DeviceBestCandidate& b) {
    if (a.idx < 0) return false;
    if (b.idx < 0) return true;
    if (a.es_factible != b.es_factible) return a.es_factible > b.es_factible;
    if (a.fitness != b.fitness) return a.fitness > b.fitness;
    return a.idx < b.idx;
}


__device__ double fitnessFinal(int valor, long long peso, long long vol,
                               long long W, long long V,
                               long long total_valor,
                               int max_cat_viol,
                               int max_incomp,
                               int max_dep,
                               int viol_cat, int viol_inc, int viol_dep) {
    long long exceso_peso = peso > W ? peso - W : 0;
    long long exceso_vol = vol > V ? vol - V : 0;

    // Fitness normalizado por combinacion convexa:
    // fitness = 0.70 * valor_norm - 0.30 * restricciones_norm.
    // Los pesos internos de restricciones tambien suman 1.0.
    double valor_norm = static_cast<double>(valor) / static_cast<double>(total_valor > 0 ? total_valor : 1);
    double exceso_peso_norm = static_cast<double>(exceso_peso) / static_cast<double>(W > 0 ? W : 1);
    double exceso_vol_norm = static_cast<double>(exceso_vol) / static_cast<double>(V > 0 ? V : 1);
    double cat_norm = static_cast<double>(viol_cat) / static_cast<double>(max_cat_viol > 0 ? max_cat_viol : 1);
    double inc_norm = static_cast<double>(viol_inc) / static_cast<double>(max_incomp > 0 ? max_incomp : 1);
    double dep_norm = static_cast<double>(viol_dep) / static_cast<double>(max_dep > 0 ? max_dep : 1);

    double restricciones_norm = 0.25 * exceso_peso_norm
                              + 0.25 * exceso_vol_norm
                              + 0.20 * cat_norm
                              + 0.15 * inc_norm
                              + 0.15 * dep_norm;

    return 0.70 * valor_norm - 0.30 * restricciones_norm;
}

// -----------------------------------------------------------------------------
// Warp Shuffle helpers.
// Estas reducciones intercambian datos entre lanes del MISMO warp sin pasar por
// memoria compartida. Se usan en 3 partes:
// 1) fitness optimizado, 2) mejor individuo factible, 3) selección por torneo.
// -----------------------------------------------------------------------------
__device__ __forceinline__ int warpReduceSumInt(int v) {
    constexpr unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(mask, v, offset);
    }
    return v;
}

__device__ __forceinline__ long long warpReduceSumLL(long long v) {
    constexpr unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(mask, v, offset);
    }
    return v;
}

__device__ __forceinline__ DeviceBestCandidate invalidCandidate() {
    DeviceBestCandidate c;
    c.fitness = -1.0e300;
    c.idx = -1;
    c.es_factible = 0;
    return c;
}

__device__ __forceinline__ bool betterCandidate(const DeviceBestCandidate& a,
                                                const DeviceBestCandidate& b) {
    if (a.idx < 0) return false;
    if (b.idx < 0) return true;
    if (a.es_factible != b.es_factible) return a.es_factible > b.es_factible;
    if (a.fitness != b.fitness) return a.fitness > b.fitness;
    return a.idx < b.idx;
}

__device__ __forceinline__ DeviceBestCandidate warpReduceBest(DeviceBestCandidate c) {
    constexpr unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        DeviceBestCandidate other;
        other.fitness = __shfl_down_sync(mask, c.fitness, offset);
        other.idx = __shfl_down_sync(mask, c.idx, offset);
        other.es_factible = __shfl_down_sync(mask, c.es_factible, offset);
        if (betterCandidate(other, c)) c = other;
    }
    return c;
}

__device__ __forceinline__ unsigned lcgHash(unsigned x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

__global__ void fitnessBasicoKernel(const unsigned char* poblacion,
                                    int pop_size,
                                    int n,
                                    const int* valores,
                                    const int* pesos,
                                    const int* volumenes,
                                    const int* categorias,
                                    long long W,
                                    long long V,
                                    long long total_valor_ref,
                                    int max_cat_viol,
                                    const int* cat_ids,
                                    const int* cat_min,
                                    const int* cat_max,
                                    int n_cat,
                                    const int* incomp_a,
                                    const int* incomp_b,
                                    int n_incomp,
                                    const int* dep_item,
                                    const int* dep_req,
                                    int n_dep,
                                    DeviceMetrics* out) {
    int ind = blockIdx.x * blockDim.x + threadIdx.x;
    if (ind >= pop_size) return;

    const unsigned char* crom = poblacion + static_cast<size_t>(ind) * n;
    int valor = 0;
    long long peso = 0;
    long long vol = 0;
    int cats[8] = {0};

    for (int i = 0; i < n; ++i) {
        if (crom[i]) {
            valor += valores[i];
            peso += pesos[i];
            vol += volumenes[i];
            int c = categorias[i];
            if (c >= 0 && c < 8) cats[c]++;
        }
    }

    int viol_cat = 0;
    for (int r = 0; r < n_cat; ++r) {
        int c = cat_ids[r];
        int cnt = (c >= 0 && c < 8) ? cats[c] : 0;
        if (cnt < cat_min[r]) viol_cat += cat_min[r] - cnt;
        if (cnt > cat_max[r]) viol_cat += cnt - cat_max[r];
    }

    int viol_inc = 0;
    for (int k = 0; k < n_incomp; ++k) {
        if (crom[incomp_a[k]] && crom[incomp_b[k]]) viol_inc++;
    }

    int viol_dep = 0;
    for (int k = 0; k < n_dep; ++k) {
        if (crom[dep_item[k]] && !crom[dep_req[k]]) viol_dep++;
    }

    long long exceso_peso = peso > W ? peso - W : 0;
    long long exceso_vol = vol > V ? vol - V : 0;

    out[ind].fitness = fitnessFinal(valor, peso, vol, W, V, total_valor_ref, max_cat_viol,
                                    n_incomp, n_dep, viol_cat, viol_inc, viol_dep);
    out[ind].valor_total = valor;
    out[ind].peso_total = peso;
    out[ind].volumen_total = vol;
    out[ind].exceso_peso = exceso_peso;
    out[ind].exceso_volumen = exceso_vol;
    out[ind].violaciones_categoria = viol_cat;
    out[ind].incompatibilidades_violadas = viol_inc;
    out[ind].dependencias_incumplidas = viol_dep;
    out[ind].es_factible = (exceso_peso == 0 && exceso_vol == 0 && viol_inc == 0 && viol_dep == 0);
}

__global__ void fitnessOptimizadoKernel(const unsigned char* poblacion,
                                        int pop_size,
                                        int n,
                                        const int* valores,
                                        const int* pesos,
                                        const int* volumenes,
                                        const int* categorias,
                                        long long W,
                                        long long V,
                                        long long total_valor_ref,
                                        int max_cat_viol,
                                        const int* cat_ids,
                                        const int* cat_min,
                                        const int* cat_max,
                                        int n_cat,
                                        const int* incomp_a,
                                        const int* incomp_b,
                                        int n_incomp,
                                        const int* dep_item,
                                        const int* dep_req,
                                        int n_dep,
                                        DeviceMetrics* out) {
    int ind = blockIdx.x;
    if (ind >= pop_size) return;

    const unsigned char* crom = poblacion + static_cast<size_t>(ind) * n;

    // Máximo 1024 threads por bloque => máximo 32 warps.
    __shared__ int s_valor_warp[32];
    __shared__ long long s_peso_warp[32];
    __shared__ long long s_vol_warp[32];
    __shared__ int s_inc_warp[32];
    __shared__ int s_dep_warp[32];
    __shared__ int s_cat[8];

    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp_id = tid >> 5;
    int n_warps = (blockDim.x + 31) >> 5;

    if (tid < 8) s_cat[tid] = 0;
    __syncthreads();

    int valor = 0;
    long long peso = 0;
    long long vol = 0;

    for (int i = tid; i < n; i += blockDim.x) {
        if (crom[i]) {
            valor += valores[i];
            peso += pesos[i];
            vol += volumenes[i];
            int c = categorias[i];
            if (c >= 0 && c < 8) atomicAdd(&s_cat[c], 1);
        }
    }

    int inc = 0;
    for (int k = tid; k < n_incomp; k += blockDim.x) {
        if (crom[incomp_a[k]] && crom[incomp_b[k]]) inc++;
    }

    int dep = 0;
    for (int k = tid; k < n_dep; k += blockDim.x) {
        if (crom[dep_item[k]] && !crom[dep_req[k]]) dep++;
    }

    // Integración 1 de Warp Shuffle:
    // reducción dentro de cada warp para los acumuladores principales del fitness.
    valor = warpReduceSumInt(valor);
    peso = warpReduceSumLL(peso);
    vol = warpReduceSumLL(vol);
    inc = warpReduceSumInt(inc);
    dep = warpReduceSumInt(dep);

    if (lane == 0) {
        s_valor_warp[warp_id] = valor;
        s_peso_warp[warp_id] = peso;
        s_vol_warp[warp_id] = vol;
        s_inc_warp[warp_id] = inc;
        s_dep_warp[warp_id] = dep;
    }
    __syncthreads();

    // Un último warp reduce los parciales de todos los warps del bloque.
    int total_valor = (tid < n_warps) ? s_valor_warp[lane] : 0;
    long long total_peso = (tid < n_warps) ? s_peso_warp[lane] : 0;
    long long total_vol = (tid < n_warps) ? s_vol_warp[lane] : 0;
    int total_inc = (tid < n_warps) ? s_inc_warp[lane] : 0;
    int total_dep = (tid < n_warps) ? s_dep_warp[lane] : 0;

    if (warp_id == 0) {
        total_valor = warpReduceSumInt(total_valor);
        total_peso = warpReduceSumLL(total_peso);
        total_vol = warpReduceSumLL(total_vol);
        total_inc = warpReduceSumInt(total_inc);
        total_dep = warpReduceSumInt(total_dep);

        if (lane == 0) {
            int viol_cat = 0;
            for (int r = 0; r < n_cat; ++r) {
                int c = cat_ids[r];
                int cnt = (c >= 0 && c < 8) ? s_cat[c] : 0;
                if (cnt < cat_min[r]) viol_cat += cat_min[r] - cnt;
                if (cnt > cat_max[r]) viol_cat += cnt - cat_max[r];
            }

            long long exceso_peso = total_peso > W ? total_peso - W : 0;
            long long exceso_vol = total_vol > V ? total_vol - V : 0;

            out[ind].fitness = fitnessFinal(total_valor, total_peso, total_vol, W, V,
                                            total_valor_ref, max_cat_viol, n_incomp, n_dep,
                                            viol_cat, total_inc, total_dep);
            out[ind].valor_total = total_valor;
            out[ind].peso_total = total_peso;
            out[ind].volumen_total = total_vol;
            out[ind].exceso_peso = exceso_peso;
            out[ind].exceso_volumen = exceso_vol;
            out[ind].violaciones_categoria = viol_cat;
            out[ind].incompatibilidades_violadas = total_inc;
            out[ind].dependencias_incumplidas = total_dep;
            out[ind].es_factible = (exceso_peso == 0 && exceso_vol == 0 &&
                                    total_inc == 0 && total_dep == 0);
        }
    }
}

__global__ void bestFeasibleWarpKernel(const DeviceMetrics* metrics,
                                       int pop_size,
                                       DeviceBestCandidate* partial_best) {
    extern __shared__ DeviceBestCandidate s_best[];

    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp_id = tid >> 5;
    int n_warps = (blockDim.x + 31) >> 5;
    int idx = blockIdx.x * blockDim.x + tid;

    DeviceBestCandidate cand = invalidCandidate();
    if (idx < pop_size) {
        cand.fitness = metrics[idx].fitness;
        cand.idx = idx;
        cand.es_factible = metrics[idx].es_factible;
    }

    // Integración 2 de Warp Shuffle:
    // reducción del mejor candidato dentro de cada warp.
    cand = warpReduceBest(cand);

    if (lane == 0) s_best[warp_id] = cand;
    __syncthreads();

    DeviceBestCandidate final_cand = invalidCandidate();
    if (warp_id == 0) {
        final_cand = (lane < n_warps) ? s_best[lane] : invalidCandidate();
        final_cand = warpReduceBest(final_cand);
        if (lane == 0) partial_best[blockIdx.x] = final_cand;
    }
}

__global__ void tournamentSelectionWarpKernel(const DeviceMetrics* metrics,
                                              int pop_size,
                                              int torneo_k,
                                              unsigned int seed,
                                              int generation,
                                              int* padres,
                                              int n_padres) {
    int global_thread = blockIdx.x * blockDim.x + threadIdx.x;
    int warp_global = global_thread >> 5;
    int lane = threadIdx.x & 31;

    if (warp_global >= n_padres) return;

    DeviceBestCandidate cand = invalidCandidate();

    // Integración 3 de Warp Shuffle:
    // un warp representa un torneo; las primeras K lanes proponen candidatos y se
    // reduce el ganador con shuffle.
    if (lane < torneo_k) {
        unsigned state = lcgHash(seed
                               ^ static_cast<unsigned>(generation * 747796405u)
                               ^ static_cast<unsigned>(warp_global * 2891336453u)
                               ^ static_cast<unsigned>(lane * 277803737u));
        int idx = static_cast<int>(state % static_cast<unsigned>(pop_size));
        cand.fitness = metrics[idx].fitness;
        cand.idx = idx;
        cand.es_factible = metrics[idx].es_factible;
    }

    cand = warpReduceBest(cand);

    if (lane == 0) padres[warp_global] = cand.idx;
}

static void copyVectorInt(const std::vector<int>& h, int*& d) {
    if (h.empty()) { d = nullptr; return; }
    CUDA_CHECK(cudaMalloc(&d, h.size() * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(int), cudaMemcpyHostToDevice));
}

static void timedMemcpy(void* dst, const void* src, size_t bytes,
                        cudaMemcpyKind kind, double& transfer_ms) {
    auto t0 = std::chrono::high_resolution_clock::now();
    CUDA_CHECK(cudaMemcpy(dst, src, bytes, kind));
    auto t1 = std::chrono::high_resolution_clock::now();
    transfer_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void subirInstanciaCUDA(const ProblemInstance& inst, CudaInstanceData& d) {
    d.n = static_cast<int>(inst.items.size());
    d.n_cat = static_cast<int>(inst.category_rules.size());
    d.n_incomp = static_cast<int>(inst.incompatibilities.size());
    d.n_dep = static_cast<int>(inst.dependencies.size());
    d.W = inst.W;
    d.V = inst.V;

    std::vector<int> valores(d.n), pesos(d.n), volumenes(d.n), categorias(d.n);
    d.total_valor = 0;
    for (int i = 0; i < d.n; ++i) {
        valores[i] = inst.items[i].valor;
        pesos[i] = inst.items[i].peso;
        volumenes[i] = inst.items[i].volumen;
        categorias[i] = inst.items[i].categoria;
        d.total_valor += inst.items[i].valor;
    }
    if (d.total_valor <= 0) d.total_valor = 1;
    copyVectorInt(valores, d.d_valores);
    copyVectorInt(pesos, d.d_pesos);
    copyVectorInt(volumenes, d.d_volumenes);
    copyVectorInt(categorias, d.d_categorias);

    std::vector<int> cat_ids(d.n_cat), cat_min(d.n_cat), cat_max(d.n_cat);
    d.max_cat_viol = 0;
    for (int i = 0; i < d.n_cat; ++i) {
        cat_ids[i] = inst.category_rules[i].categoria;
        cat_min[i] = inst.category_rules[i].minimo;
        cat_max[i] = inst.category_rules[i].maximo;
        d.max_cat_viol += std::max(inst.category_rules[i].maximo, inst.category_rules[i].minimo);
    }
    d.max_cat_viol = std::max(1, std::max(d.max_cat_viol, d.n));
    copyVectorInt(cat_ids, d.d_cat_ids);
    copyVectorInt(cat_min, d.d_cat_min);
    copyVectorInt(cat_max, d.d_cat_max);

    std::vector<int> ia(d.n_incomp), ib(d.n_incomp);
    for (int i = 0; i < d.n_incomp; ++i) {
        ia[i] = inst.incompatibilities[i].first;
        ib[i] = inst.incompatibilities[i].second;
    }
    copyVectorInt(ia, d.d_incomp_a);
    copyVectorInt(ib, d.d_incomp_b);

    std::vector<int> di(d.n_dep), dr(d.n_dep);
    for (int i = 0; i < d.n_dep; ++i) {
        di[i] = inst.dependencies[i].first;
        dr[i] = inst.dependencies[i].second;
    }
    copyVectorInt(di, d.d_dep_item);
    copyVectorInt(dr, d.d_dep_req);
}

void liberarInstanciaCUDA(CudaInstanceData& d) {
    cudaFree(d.d_valores); cudaFree(d.d_pesos); cudaFree(d.d_volumenes); cudaFree(d.d_categorias);
    cudaFree(d.d_cat_ids); cudaFree(d.d_cat_min); cudaFree(d.d_cat_max);
    cudaFree(d.d_incomp_a); cudaFree(d.d_incomp_b); cudaFree(d.d_dep_item); cudaFree(d.d_dep_req);
    d = CudaInstanceData{};
}

static void copiarMetricas(DeviceMetrics* d_out,
                           int pop_size,
                           std::vector<IndividualMetrics>& metricas,
                           double& transfer_ms) {
    std::vector<DeviceMetrics> h(pop_size);
    timedMemcpy(h.data(), d_out, pop_size * sizeof(DeviceMetrics),
                cudaMemcpyDeviceToHost, transfer_ms);

    metricas.resize(pop_size);
    for (int i = 0; i < pop_size; ++i) {
        metricas[i].fitness = h[i].fitness;
        metricas[i].valor_total = h[i].valor_total;
        metricas[i].peso_total = h[i].peso_total;
        metricas[i].volumen_total = h[i].volumen_total;
        metricas[i].exceso_peso = h[i].exceso_peso;
        metricas[i].exceso_volumen = h[i].exceso_volumen;
        metricas[i].violaciones_categoria = h[i].violaciones_categoria;
        metricas[i].incompatibilidades_violadas = h[i].incompatibilidades_violadas;
        metricas[i].dependencias_incumplidas = h[i].dependencias_incumplidas;
        metricas[i].es_factible = h[i].es_factible != 0;
    }
}

static int copiarMejorParcial(DeviceBestCandidate* d_partial,
                              int n_blocks,
                              double& transfer_ms) {
    std::vector<DeviceBestCandidate> h(n_blocks);
    timedMemcpy(h.data(), d_partial, n_blocks * sizeof(DeviceBestCandidate),
                cudaMemcpyDeviceToHost, transfer_ms);

    DeviceBestCandidate best = invalidCandidateHost();
    for (const auto& c : h) {
        if (betterCandidateHost(c, best)) best = c;
    }
    return best.idx;
}

static void medirKernelFitnessBasico(const CudaInstanceData& d,
                                     const unsigned char* d_poblacion,
                                     int pop_size,
                                     int block_size,
                                     DeviceMetrics* d_out,
                                     double& kernel_ms) {
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    int grid = (pop_size + block_size - 1) / block_size;
    CUDA_CHECK(cudaEventRecord(start));
    fitnessBasicoKernel<<<grid, block_size>>>(d_poblacion, pop_size, d.n, d.d_valores, d.d_pesos, d.d_volumenes,
        d.d_categorias, d.W, d.V, d.total_valor, d.max_cat_viol, d.d_cat_ids, d.d_cat_min, d.d_cat_max, d.n_cat, d.d_incomp_a, d.d_incomp_b,
        d.n_incomp, d.d_dep_item, d.d_dep_req, d.n_dep, d_out);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    kernel_ms += ms;
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
}

void evaluarFitnessCudaBasica(const CudaInstanceData& d,
                              const unsigned char* d_poblacion,
                              int pop_size,
                              int block_size,
                              std::vector<IndividualMetrics>& metricas,
                              double& kernel_ms,
                              double& transfer_ms) {
    DeviceMetrics* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, pop_size * sizeof(DeviceMetrics)));

    medirKernelFitnessBasico(d, d_poblacion, pop_size, block_size, d_out, kernel_ms);
    copiarMetricas(d_out, pop_size, metricas, transfer_ms);

    cudaFree(d_out);
}

void evaluarFitnessCudaOptimizada(const CudaInstanceData& d,
                                  const unsigned char* d_poblacion,
                                  int pop_size,
                                  int block_size,
                                  std::vector<IndividualMetrics>& metricas,
                                  double& kernel_ms,
                                  double& transfer_ms,
                                  int* best_idx_gpu,
                                  std::vector<int>* padres_out,
                                  unsigned int seed,
                                  int generation,
                                  int torneo_k) {
    DeviceMetrics* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, pop_size * sizeof(DeviceMetrics)));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    fitnessOptimizadoKernel<<<pop_size, block_size>>>(d_poblacion, pop_size, d.n, d.d_valores, d.d_pesos, d.d_volumenes,
        d.d_categorias, d.W, d.V, d.total_valor, d.max_cat_viol, d.d_cat_ids, d.d_cat_min, d.d_cat_max, d.n_cat, d.d_incomp_a, d.d_incomp_b,
        d.n_incomp, d.d_dep_item, d.d_dep_req, d.n_dep, d_out);
    CUDA_CHECK(cudaGetLastError());

    int best_blocks = (pop_size + block_size - 1) / block_size;
    DeviceBestCandidate* d_best = nullptr;
    CUDA_CHECK(cudaMalloc(&d_best, best_blocks * sizeof(DeviceBestCandidate)));
    size_t shmem_best = ((block_size + 31) / 32) * sizeof(DeviceBestCandidate);
    bestFeasibleWarpKernel<<<best_blocks, block_size, shmem_best>>>(d_out, pop_size, d_best);
    CUDA_CHECK(cudaGetLastError());

    int* d_padres = nullptr;
    int n_padres = 0;
    if (padres_out != nullptr) {
        n_padres = pop_size * 2;
        CUDA_CHECK(cudaMalloc(&d_padres, n_padres * sizeof(int)));
        int threads = block_size;
        int warps_por_bloque = threads / 32;
        int blocks_torneo = (n_padres + warps_por_bloque - 1) / warps_por_bloque;
        tournamentSelectionWarpKernel<<<blocks_torneo, threads>>>(d_out, pop_size, torneo_k,
                                                                  seed, generation,
                                                                  d_padres, n_padres);
        CUDA_CHECK(cudaGetLastError());
    }

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    kernel_ms += ms;

    if (best_idx_gpu != nullptr) {
        *best_idx_gpu = copiarMejorParcial(d_best, best_blocks, transfer_ms);
    }

    if (padres_out != nullptr) {
        padres_out->resize(n_padres);
        timedMemcpy(padres_out->data(), d_padres, n_padres * sizeof(int),
                    cudaMemcpyDeviceToHost, transfer_ms);
    }

    copiarMetricas(d_out, pop_size, metricas, transfer_ms);

    cudaFree(d_padres);
    cudaFree(d_best);
    cudaFree(d_out);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
}
