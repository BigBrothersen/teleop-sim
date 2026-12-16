#include <cstdio>
#include <string_view>

#include "../include/arm_kinematics.hpp"

static bool known_scenario(std::string_view name) {
    for (std::string_view s : {"nominal", "unreachable", "nan", "stall"})
        if (name == s) return true;
    return false;
}

int main(int argc, char** argv) {
    if (argc != 3 || std::string_view(argv[1]) != "--scenario" || !known_scenario(argv[2])) {
        std::fprintf(stderr, "usage: %s --scenario nominal|unreachable|nan|stall\n", argv[0]);
        return 2;
    }
    // Milestone 2: build the arm, the hand source and the pipeline here, then run the scenario.
    std::fprintf(stderr, "scenario '%s' is not implemented yet\n", argv[2]);
    return 1;
}
