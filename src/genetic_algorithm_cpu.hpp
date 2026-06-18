#pragma once
#include "instance_loader.hpp"
#include <random>
#include <string>
#include <vector>

struct GAParams {
    int pop_size = 1024;
    int max_generaciones = 300;
    double prob_cruzamiento = 0.85;
    double prob_mutacion = 0.15;  // Probabilidad de mutacion por individuo, no por gen.
    int torneo_k = 15;            // Torneo uniforme con 15 candidatos, segun indicacion docente.
    int sin_mejora_max = 100;
    unsigned int seed = 42;
    int block_size = 256;
};

struct IndividualMetrics {
    double fitness = 0.0;
    int valor_total = 0;
    long long peso_total = 0;
    long long volumen_total = 0;
    long long exceso_peso = 0;
    long long exceso_volumen = 0;
    int violaciones_categoria = 0;
    int incompatibilidades_violadas = 0;
    int dependencias_incumplidas = 0;
    bool es_factible = false;
};

struct GAResult {
    std::string variante;
    std::string instancia;
    int n_items = 0;
    int poblacion = 0;
    int generaciones_configuradas = 0;
    int generaciones_usadas = 0;
    int block_size = 0;
    unsigned int seed = 0;
    double tiempo_total_ms = 0.0;
    double tiempo_kernel_ms = 0.0;
    double tiempo_transferencias_ms = 0.0;
    int mejor_valor = 0;
    double mejor_fitness = 0.0;
    long long mejor_peso = 0;
    long long mejor_volumen = 0;
    long long exceso_peso = 0;
    long long exceso_volumen = 0;
    int violaciones_categoria = 0;
    int incompatibilidades_violadas = 0;
    int dependencias_incumplidas = 0;
    double porcentaje_factibles = 0.0;
    bool es_factible = false;
    std::vector<unsigned char> mejor_cromosoma;
};

namespace FitnessParams {
    // Fitness normalizado por combinacion convexa.
    // W_VALUE + W_RESTRICTIONS = 1.0
    constexpr double W_VALUE = 0.70;
    constexpr double W_RESTRICTIONS = 0.30;

    // Pesos internos de restricciones. La suma es 1.0.
    constexpr double W_PESO = 0.25;
    constexpr double W_VOLUMEN = 0.25;
    constexpr double W_CATEGORIA = 0.20;
    constexpr double W_INCOMPATIBILIDAD = 0.15;
    constexpr double W_DEPENDENCIA = 0.15;
}

IndividualMetrics evaluarCromosomaCPU(const std::vector<unsigned char>& crom,
                                      const ProblemInstance& inst);

void repairToFeasible(std::vector<unsigned char>& crom,
                      const ProblemInstance& inst);

void copiarMetricasAResultado(const IndividualMetrics& m,
                              const std::vector<unsigned char>& crom,
                              GAResult& result);

GAResult runGA_CPU(const ProblemInstance& inst,
                   const GAParams& params,
                   const std::string& instance_name);

void inicializarPoblacion(std::vector<unsigned char>& poblacion,
                          int pop_size,
                          int n,
                          const ProblemInstance& inst,
                          unsigned int seed);

void construirSiguienteGeneracion(std::vector<unsigned char>& poblacion,
                                  const std::vector<IndividualMetrics>& metricas,
                                  const GAParams& params,
                                  const ProblemInstance& inst,
                                  std::mt19937& rng);

void imprimirResultado(const GAResult& r);
void appendResultadoCSV(const std::string& path, const GAResult& r);
