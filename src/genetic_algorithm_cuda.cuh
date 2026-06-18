#pragma once
#include "genetic_algorithm_cpu.hpp"
#include "instance_loader.hpp"
#include <string>

GAResult runGA_CUDABasica(const ProblemInstance& inst,
                          const GAParams& params,
                          const std::string& instance_name);

GAResult runGA_CUDAOptimizada(const ProblemInstance& inst,
                              const GAParams& params,
                              const std::string& instance_name);
