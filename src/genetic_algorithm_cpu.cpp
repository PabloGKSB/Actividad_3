#include "genetic_algorithm_cpu.hpp"
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>

static int idx2(int ind, int item, int n) { return ind * n + item; }

IndividualMetrics evaluarCromosomaCPU(const std::vector<unsigned char>& crom,
                                      const ProblemInstance& inst) {
    IndividualMetrics m;
    const int n = static_cast<int>(inst.items.size());
    int cats[8] = {0};

    for (int i = 0; i < n; ++i) {
        if (crom[i]) {
            m.valor_total += inst.items[i].valor;
            m.peso_total += inst.items[i].peso;
            m.volumen_total += inst.items[i].volumen;
            int c = inst.items[i].categoria;
            if (c >= 0 && c < 8) cats[c]++;
        }
    }

    m.exceso_peso = std::max(0LL, m.peso_total - inst.W);
    m.exceso_volumen = std::max(0LL, m.volumen_total - inst.V);

    for (const auto& rule : inst.category_rules) {
        int c = rule.categoria;
        int cnt = (c >= 0 && c < 8) ? cats[c] : 0;
        if (cnt < rule.minimo) m.violaciones_categoria += (rule.minimo - cnt);
        if (cnt > rule.maximo) m.violaciones_categoria += (cnt - rule.maximo);
    }

    for (const auto& p : inst.incompatibilities) {
        if (crom[p.first] && crom[p.second]) m.incompatibilidades_violadas++;
    }
    for (const auto& d : inst.dependencies) {
        if (crom[d.first] && !crom[d.second]) m.dependencias_incumplidas++;
    }

    m.es_factible = (m.exceso_peso == 0 && m.exceso_volumen == 0 &&
                     m.incompatibilidades_violadas == 0 &&
                     m.dependencias_incumplidas == 0);

    // Fitness normalizado por combinacion convexa.
    // Se evita mezclar escalas distintas mediante penalizaciones fijas.
    long long total_valor = 0;
    for (const auto& it : inst.items) total_valor += it.valor;
    total_valor = std::max(1LL, total_valor);

    int max_cat_viol = 0;
    for (const auto& rule : inst.category_rules) {
        max_cat_viol += std::max(rule.maximo, rule.minimo);
    }
    max_cat_viol = std::max(1, std::max(max_cat_viol, n));

    const double valor_norm = static_cast<double>(m.valor_total) / static_cast<double>(total_valor);
    const double exceso_peso_norm = static_cast<double>(m.exceso_peso) / static_cast<double>(std::max(1LL, inst.W));
    const double exceso_vol_norm = static_cast<double>(m.exceso_volumen) / static_cast<double>(std::max(1LL, inst.V));
    const double cat_norm = static_cast<double>(m.violaciones_categoria) / static_cast<double>(max_cat_viol);
    const double inc_norm = static_cast<double>(m.incompatibilidades_violadas) / static_cast<double>(std::max(1, static_cast<int>(inst.incompatibilities.size())));
    const double dep_norm = static_cast<double>(m.dependencias_incumplidas) / static_cast<double>(std::max(1, static_cast<int>(inst.dependencies.size())));

    const double restr_norm = FitnessParams::W_PESO * exceso_peso_norm
                            + FitnessParams::W_VOLUMEN * exceso_vol_norm
                            + FitnessParams::W_CATEGORIA * cat_norm
                            + FitnessParams::W_INCOMPATIBILIDAD * inc_norm
                            + FitnessParams::W_DEPENDENCIA * dep_norm;

    m.fitness = FitnessParams::W_VALUE * valor_norm
              - FitnessParams::W_RESTRICTIONS * restr_norm;
    return m;
}

static double itemRatio(const ProblemInstance& inst, int item_id) {
    const Item& it = inst.items[item_id];
    return static_cast<double>(it.valor) / static_cast<double>(std::max(1, it.peso + it.volumen));
}

static void recomputarTotalesHard(const std::vector<unsigned char>& crom,
                                  const ProblemInstance& inst,
                                  long long& peso,
                                  long long& volumen) {
    peso = 0;
    volumen = 0;
    const int n = static_cast<int>(inst.items.size());
    for (int i = 0; i < n; ++i) {
        if (crom[i]) {
            peso += inst.items[i].peso;
            volumen += inst.items[i].volumen;
        }
    }
}

static bool tieneIncompatibilidadConSeleccionados(const std::vector<unsigned char>& crom,
                                                  const ProblemInstance& inst,
                                                  int item_id) {
    for (const auto& p : inst.incompatibilities) {
        if (p.first == item_id && crom[p.second]) return true;
        if (p.second == item_id && crom[p.first]) return true;
    }
    return false;
}

// Reparación determinística de restricciones duras.
// No fuerza reglas de categoría, porque en el enunciado pueden tratarse como blandas.
void repairToFeasible(std::vector<unsigned char>& crom,
                      const ProblemInstance& inst) {
    const int n = static_cast<int>(inst.items.size());
    if (static_cast<int>(crom.size()) != n) crom.resize(n, 0);

    long long peso = 0;
    long long volumen = 0;
    recomputarTotalesHard(crom, inst, peso, volumen);

    auto remove_item = [&](int id) {
        if (id >= 0 && id < n && crom[id]) {
            crom[id] = 0;
            peso -= inst.items[id].peso;
            volumen -= inst.items[id].volumen;
            return true;
        }
        return false;
    };

    auto add_item_if_safe = [&](int id) {
        if (id < 0 || id >= n || crom[id]) return false;
        const Item& it = inst.items[id];
        if (peso + it.peso > inst.W || volumen + it.volumen > inst.V) return false;
        if (tieneIncompatibilidadConSeleccionados(crom, inst, id)) return false;
        crom[id] = 1;
        peso += it.peso;
        volumen += it.volumen;
        return true;
    };

    const int max_passes = std::max(8, std::min(64, n));
    for (int pass = 0; pass < max_passes; ++pass) {
        bool changed = false;

        // 1) Dependencias: si A requiere B, se intenta agregar B; si no cabe, se elimina A.
        for (const auto& d : inst.dependencies) {
            int item = d.first;
            int req = d.second;
            if (item < 0 || item >= n || req < 0 || req >= n) continue;
            if (crom[item] && !crom[req]) {
                if (!add_item_if_safe(req)) {
                    changed |= remove_item(item);
                } else {
                    changed = true;
                }
            }
        }

        // 2) Incompatibilidades: si ambos están seleccionados, se elimina el de menor ratio.
        for (const auto& p : inst.incompatibilities) {
            int a = p.first;
            int b = p.second;
            if (a < 0 || a >= n || b < 0 || b >= n) continue;
            if (crom[a] && crom[b]) {
                double ra = itemRatio(inst, a);
                double rb = itemRatio(inst, b);
                int quitar = (ra < rb || (ra == rb && inst.items[a].valor <= inst.items[b].valor)) ? a : b;
                changed |= remove_item(quitar);
            }
        }

        // 3) Capacidad: quitar ítems de peor ratio hasta cumplir peso y volumen.
        if (peso > inst.W || volumen > inst.V) {
            std::vector<int> selected;
            selected.reserve(n);
            for (int i = 0; i < n; ++i) if (crom[i]) selected.push_back(i);
            std::sort(selected.begin(), selected.end(), [&](int a, int b) {
                double ra = itemRatio(inst, a);
                double rb = itemRatio(inst, b);
                if (ra != rb) return ra < rb;
                return inst.items[a].valor < inst.items[b].valor;
            });
            for (int id : selected) {
                if (peso <= inst.W && volumen <= inst.V) break;
                changed |= remove_item(id);
            }
        }

        IndividualMetrics m = evaluarCromosomaCPU(crom, inst);
        if (m.es_factible) return;
        if (!changed && m.exceso_peso == 0 && m.exceso_volumen == 0) break;
    }

    // Fallback conservador: limpia conflictos restantes y garantiza factibilidad dura.
    for (const auto& d : inst.dependencies) {
        if (d.first >= 0 && d.first < n && d.second >= 0 && d.second < n) {
            if (crom[d.first] && !crom[d.second]) remove_item(d.first);
        }
    }
    for (const auto& p : inst.incompatibilities) {
        if (p.first >= 0 && p.first < n && p.second >= 0 && p.second < n) {
            if (crom[p.first] && crom[p.second]) {
                int quitar = itemRatio(inst, p.first) < itemRatio(inst, p.second) ? p.first : p.second;
                remove_item(quitar);
            }
        }
    }
    if (peso > inst.W || volumen > inst.V) {
        std::vector<int> selected;
        for (int i = 0; i < n; ++i) if (crom[i]) selected.push_back(i);
        std::sort(selected.begin(), selected.end(), [&](int a, int b) {
            return itemRatio(inst, a) < itemRatio(inst, b);
        });
        for (int id : selected) {
            if (peso <= inst.W && volumen <= inst.V) break;
            remove_item(id);
        }
    }
}

void copiarMetricasAResultado(const IndividualMetrics& m,
                              const std::vector<unsigned char>& crom,
                              GAResult& result) {
    result.es_factible = m.es_factible;
    result.mejor_fitness = m.fitness;
    result.mejor_valor = m.valor_total;
    result.mejor_peso = m.peso_total;
    result.mejor_volumen = m.volumen_total;
    result.exceso_peso = m.exceso_peso;
    result.exceso_volumen = m.exceso_volumen;
    result.violaciones_categoria = m.violaciones_categoria;
    result.incompatibilidades_violadas = m.incompatibilidades_violadas;
    result.dependencias_incumplidas = m.dependencias_incumplidas;
    result.mejor_cromosoma = crom;
}

static std::vector<unsigned char> greedyCromosoma(const ProblemInstance& inst, std::mt19937& rng) {
    const int n = static_cast<int>(inst.items.size());
    std::vector<int> orden(n);
    std::iota(orden.begin(), orden.end(), 0);
    std::shuffle(orden.begin(), orden.end(), rng);
    std::stable_sort(orden.begin(), orden.end(), [&](int a, int b) {
        double ra = static_cast<double>(inst.items[a].valor) / std::max(1, inst.items[a].peso + inst.items[a].volumen);
        double rb = static_cast<double>(inst.items[b].valor) / std::max(1, inst.items[b].peso + inst.items[b].volumen);
        return ra > rb;
    });

    std::vector<unsigned char> crom(n, 0);
    long long peso = 0, vol = 0;
    for (int id : orden) {
        const Item& it = inst.items[id];
        if (peso + it.peso > inst.W || vol + it.volumen > inst.V) continue;
        bool ok = true;
        for (const auto& p : inst.incompatibilities) {
            if ((p.first == id && crom[p.second]) || (p.second == id && crom[p.first])) {
                ok = false;
                break;
            }
        }
        if (!ok) continue;
        crom[id] = 1;
        peso += it.peso;
        vol += it.volumen;
    }
    return crom;
}

void inicializarPoblacion(std::vector<unsigned char>& poblacion,
                          int pop_size,
                          int n,
                          const ProblemInstance& inst,
                          unsigned int seed) {
    poblacion.assign(static_cast<size_t>(pop_size) * n, 0);
    std::mt19937 rng(seed);
    double p_random = 0.20;
    if (n >= 10000) p_random = 0.05;
    else if (n >= 1000) p_random = 0.10;
    std::bernoulli_distribution bit(p_random);

    for (int i = 0; i < pop_size; ++i) {
        std::vector<unsigned char> crom(n, 0);
        if (i < pop_size / 2) {
            crom = greedyCromosoma(inst, rng);
        } else {
            for (int j = 0; j < n; ++j) crom[j] = bit(rng) ? 1 : 0;
        }
        repairToFeasible(crom, inst);
        std::copy(crom.begin(), crom.end(), poblacion.begin() + static_cast<size_t>(i) * n);
    }
}

static int torneo(const std::vector<IndividualMetrics>& metricas, int k, std::mt19937& rng) {
    std::uniform_int_distribution<int> dist(0, static_cast<int>(metricas.size()) - 1);
    int best = dist(rng);
    for (int i = 1; i < k; ++i) {
        int c = dist(rng);
        if (metricas[c].fitness > metricas[best].fitness) best = c;
    }
    return best;
}

void construirSiguienteGeneracion(std::vector<unsigned char>& poblacion,
                                  const std::vector<IndividualMetrics>& metricas,
                                  const GAParams& params,
                                  const ProblemInstance& inst,
                                  std::mt19937& rng) {
    const int pop = params.pop_size;
    const int n = static_cast<int>(inst.items.size());
    std::vector<unsigned char> nueva(static_cast<size_t>(pop) * n, 0);

    std::vector<int> ranking(pop);
    std::iota(ranking.begin(), ranking.end(), 0);
    std::sort(ranking.begin(), ranking.end(), [&](int a, int b) {
        return metricas[a].fitness > metricas[b].fitness;
    });

    const int elites = std::max(1, pop / 20);
    for (int e = 0; e < elites; ++e) {
        int src = ranking[e];
        std::copy(poblacion.begin() + static_cast<size_t>(src) * n,
                  poblacion.begin() + static_cast<size_t>(src + 1) * n,
                  nueva.begin() + static_cast<size_t>(e) * n);
    }

    std::uniform_real_distribution<double> prob(0.0, 1.0);
    std::uniform_int_distribution<int> corte_dist(1, std::max(1, n - 1));
    int pos = elites;
    while (pos < pop) {
        int p1 = torneo(metricas, params.torneo_k, rng);
        int p2 = torneo(metricas, params.torneo_k, rng);
        int corte = corte_dist(rng);
        bool cruza = prob(rng) < params.prob_cruzamiento;

        for (int h = 0; h < 2 && pos + h < pop; ++h) {
            for (int j = 0; j < n; ++j) {
                int source;
                if (!cruza) source = (h == 0 ? p1 : p2);
                else source = (j < corte ? (h == 0 ? p1 : p2) : (h == 0 ? p2 : p1));
                unsigned char gene = poblacion[idx2(source, j, n)];
                if (prob(rng) < params.prob_mutacion) gene = static_cast<unsigned char>(1 - gene);
                nueva[idx2(pos + h, j, n)] = gene;
            }
            std::vector<unsigned char> hijo(n);
            std::copy(nueva.begin() + static_cast<size_t>(pos + h) * n,
                      nueva.begin() + static_cast<size_t>(pos + h + 1) * n,
                      hijo.begin());
            repairToFeasible(hijo, inst);
            std::copy(hijo.begin(), hijo.end(), nueva.begin() + static_cast<size_t>(pos + h) * n);
        }
        pos += 2;
    }
    poblacion.swap(nueva);
}

static GAResult ejecutarGA_CPUoBase(const ProblemInstance& inst,
                                    const GAParams& params,
                                    const std::string& instance_name) {
    const int n = static_cast<int>(inst.items.size());
    std::vector<unsigned char> poblacion;
    inicializarPoblacion(poblacion, params.pop_size, n, inst, params.seed);
    std::vector<IndividualMetrics> metricas(params.pop_size);
    std::mt19937 rng(params.seed + 777);

    GAResult result;
    result.variante = "cpu";
    result.instancia = instance_name;
    result.n_items = n;
    result.poblacion = params.pop_size;
    result.generaciones_configuradas = params.max_generaciones;
    result.block_size = 0;
    result.seed = params.seed;
    result.mejor_fitness = -1e100;

    int sin_mejora = 0;
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int gen = 0; gen < params.max_generaciones; ++gen) {
        for (int i = 0; i < params.pop_size; ++i) {
            std::vector<unsigned char> crom(poblacion.begin() + static_cast<size_t>(i) * n,
                                            poblacion.begin() + static_cast<size_t>(i + 1) * n);
            metricas[i] = evaluarCromosomaCPU(crom, inst);
        }

        int factibles = 0;
        bool hubo_mejora = false;
        for (int i = 0; i < params.pop_size; ++i) {
            if (metricas[i].es_factible) factibles++;
            bool mejor_factible = metricas[i].es_factible && !result.es_factible;
            bool mejora = metricas[i].es_factible == result.es_factible && metricas[i].fitness > result.mejor_fitness;
            if (mejor_factible || mejora) {
                std::vector<unsigned char> crom(poblacion.begin() + static_cast<size_t>(i) * n,
                                                poblacion.begin() + static_cast<size_t>(i + 1) * n);
                copiarMetricasAResultado(metricas[i], crom, result);
                hubo_mejora = true;
            }
        }
        result.porcentaje_factibles = 100.0 * static_cast<double>(factibles) / static_cast<double>(params.pop_size);
        if (hubo_mejora) sin_mejora = 0;

        result.generaciones_usadas = gen + 1;
        if (!hubo_mejora) sin_mejora++;
        if (sin_mejora >= params.sin_mejora_max) break;
        construirSiguienteGeneracion(poblacion, metricas, params, inst, rng);
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    result.tiempo_total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (!result.es_factible && !result.mejor_cromosoma.empty()) {
        repairToFeasible(result.mejor_cromosoma, inst);
        IndividualMetrics repaired = evaluarCromosomaCPU(result.mejor_cromosoma, inst);
        copiarMetricasAResultado(repaired, result.mejor_cromosoma, result);
    }
    return result;
}

GAResult runGA_CPU(const ProblemInstance& inst,
                   const GAParams& params,
                   const std::string& instance_name) {
    return ejecutarGA_CPUoBase(inst, params, instance_name);
}

void imprimirResultado(const GAResult& r) {
    std::cout << "\n=== Resultado " << r.variante << " ===\n";
    std::cout << "Instancia: " << r.instancia << " | Items: " << r.n_items << "\n";
    std::cout << "Poblacion: " << r.poblacion << " | Generaciones: " << r.generaciones_usadas
              << "/" << r.generaciones_configuradas << " | Block: " << r.block_size
              << " | Seed: " << r.seed << "\n";
    std::cout << "Mejor valor: " << r.mejor_valor << " | Fitness: " << std::fixed << std::setprecision(2)
              << r.mejor_fitness << "\n";
    std::cout << "Peso/Volumen: " << r.mejor_peso << "/" << r.mejor_volumen
              << " | Factible: " << (r.es_factible ? "si" : "no") << "\n";
    std::cout << "Excesos P/V: " << r.exceso_peso << "/" << r.exceso_volumen
              << " | Viol. cat/inc/dep: " << r.violaciones_categoria << "/"
              << r.incompatibilidades_violadas << "/" << r.dependencias_incumplidas
              << " | % factibles ult. gen: " << std::setprecision(2) << r.porcentaje_factibles << "\n";
    std::cout << "Tiempo total ms: " << std::setprecision(3) << r.tiempo_total_ms
              << " | Kernel ms: " << r.tiempo_kernel_ms
              << " | Transferencias ms: " << r.tiempo_transferencias_ms << "\n";
}

void appendResultadoCSV(const std::string& path, const GAResult& r) {
    std::filesystem::create_directories(std::filesystem::path(path).parent_path());
    bool nuevo = !std::filesystem::exists(path) || std::filesystem::file_size(path) == 0;
    std::ofstream out(path, std::ios::app);
    if (!out) throw std::runtime_error("No se pudo escribir CSV: " + path);
    if (nuevo) {
        out << "variante,instancia,n_items,poblacion,generaciones_configuradas,generaciones_usadas,block_size,semilla,tiempo_total_ms,tiempo_kernel_ms,tiempo_transferencias_ms,mejor_valor,mejor_fitness,mejor_peso,mejor_volumen,exceso_peso,exceso_volumen,violaciones_categoria,incompatibilidades_violadas,dependencias_incumplidas,porcentaje_factibles,es_factible\n";
    }
    out << r.variante << ',' << r.instancia << ',' << r.n_items << ',' << r.poblacion << ','
        << r.generaciones_configuradas << ',' << r.generaciones_usadas << ',' << r.block_size << ','
        << r.seed << ',' << std::fixed << std::setprecision(6) << r.tiempo_total_ms << ','
        << r.tiempo_kernel_ms << ',' << r.tiempo_transferencias_ms << ',' << r.mejor_valor << ','
        << r.mejor_fitness << ',' << r.mejor_peso << ',' << r.mejor_volumen << ','
        << r.exceso_peso << ',' << r.exceso_volumen << ',' << r.violaciones_categoria << ','
        << r.incompatibilidades_violadas << ',' << r.dependencias_incumplidas << ','
        << r.porcentaje_factibles << ',' << (r.es_factible ? "true" : "false") << '\n';
}
