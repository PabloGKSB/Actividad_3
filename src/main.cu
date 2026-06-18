#include "instance_loader.hpp"
#include "genetic_algorithm_cpu.hpp"
#include "genetic_algorithm_cuda.cuh"
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

static bool isPowerOfTwo(int x) {
    return x > 0 && (x & (x - 1)) == 0;
}

struct CLIArgs {
    std::string instance_folder = "data/small";
    std::string variant = "cpu";
    int population = 1024;
    int generations = 300;
    int block_size = 256;
    unsigned int seed = 42;
    std::string output = "results/resultados.csv";
};

static void usage(const char* prog) {
    std::cout << "Uso:\n  " << prog << " --instance data/small --variant cpu|cuda_basica|cuda_optimizada "
              << "--population 1024 --generations 300 --block 256 --seed 42\n\n"
              << "Opciones:\n"
              << "  --instance <carpeta>       Carpeta con items.csv, config.csv, reglas y restricciones\n"
              << "  --variant <nombre>         cpu | cuda_basica | cuda_optimizada\n"
              << "  --population <N>           Tamano de poblacion\n"
              << "  --generations <N>          Numero maximo de generaciones\n"
              << "  --block <N>                Threads por bloque CUDA\n"
              << "  --seed <N>                 Semilla reproducible\n"
              << "  --output <archivo.csv>     Ruta del CSV de resultados\n";
}

static CLIArgs parse(int argc, char** argv) {
    CLIArgs a;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto need = [&](const std::string& name) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Falta valor para " + name);
            return argv[++i];
        };
        if (k == "--help" || k == "-h") { usage(argv[0]); std::exit(0); }
        else if (k == "--instance") a.instance_folder = need(k);
        else if (k == "--variant") a.variant = need(k);
        else if (k == "--population") a.population = std::stoi(need(k));
        else if (k == "--generations") a.generations = std::stoi(need(k));
        else if (k == "--block") a.block_size = std::stoi(need(k));
        else if (k == "--seed") a.seed = static_cast<unsigned int>(std::stoul(need(k)));
        else if (k == "--output") a.output = need(k);
        else throw std::runtime_error("Argumento desconocido: " + k);
    }
    if (a.population < 4) throw std::runtime_error("La poblacion debe ser >= 4");
    if (a.population % 2 != 0) a.population++;
    if (a.generations <= 0) throw std::runtime_error("Generaciones debe ser > 0");
    if (a.block_size <= 0 || a.block_size > 1024) {
        throw std::runtime_error("Block debe estar entre 1 y 1024");
    }
    if (a.variant != "cpu" && a.variant != "cuda_basica" && a.variant != "cuda_optimizada") {
        throw std::runtime_error("Variante invalida: " + a.variant);
    }
    if (a.variant == "cuda_optimizada") {
        bool block_valido = (a.block_size == 128 || a.block_size == 256 ||
                             a.block_size == 512 || a.block_size == 1024);
        if (!block_valido || !isPowerOfTwo(a.block_size) || a.block_size % 32 != 0) {
            throw std::runtime_error("Para cuda_optimizada, --block debe ser 128, 256, 512 o 1024 "
                                     "(potencia de 2 y multiplo de 32 para Warp Shuffle)");
        }
    }
    return a;
}

static std::string basenameFolder(const std::string& p) {
    std::filesystem::path x(p);
    return x.filename().string().empty() ? x.parent_path().filename().string() : x.filename().string();
}

int main(int argc, char** argv) {
    try {
        CLIArgs args = parse(argc, argv);
        GAParams params;
        params.pop_size = args.population;
        params.max_generaciones = args.generations;
        params.seed = args.seed;
        params.block_size = args.block_size;

        std::cout << "Actividad mochila CUDA - Algoritmo genetico\n";
        std::cout << "Instancia: " << args.instance_folder << "\n";
        std::cout << "Variante: " << args.variant << "\n";
        std::cout << "Poblacion: " << args.population << " | Generaciones: " << args.generations
                  << " | Block: " << args.block_size << " | Seed: " << args.seed << "\n";

        ProblemInstance inst = loadInstance(args.instance_folder);
        std::string instance_name = basenameFolder(args.instance_folder);

        GAResult r;
        if (args.variant == "cpu") r = runGA_CPU(inst, params, instance_name);
        else if (args.variant == "cuda_basica") r = runGA_CUDABasica(inst, params, instance_name);
        else r = runGA_CUDAOptimizada(inst, params, instance_name);

        imprimirResultado(r);
        appendResultadoCSV(args.output, r);
        std::cout << "Resultado agregado en: " << args.output << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        usage(argv[0]);
        return 1;
    }
}
