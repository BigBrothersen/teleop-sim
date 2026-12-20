#include "csv_writer.hpp"

#include <cstdio>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

enum class Scenario { Nominal, Unreachable, Nan, Stall };

static std::optional<Scenario> parse_scenario(std::string_view name) {
    if (name == "nominal")     return Scenario::Nominal;
    if (name == "unreachable") return Scenario::Unreachable;
    if (name == "nan")         return Scenario::Nan;
    if (name == "stall")       return Scenario::Stall;
    return std::nullopt;
}

// Milestone 2: build the arm, the hand and the pipeline here, run 10,000 ticks of simulated time
// and call csv.write(record) after every cycle. Return true when the run has finished.
static bool run_scenario(Scenario /*scenario*/, CsvWriter& /*csv*/) {
    std::fprintf(stderr, "run_scenario() is not implemented yet\n");
    return false;
}

int main(int argc, char** argv) {
    std::optional<Scenario> scenario;
    if (argc == 3 && std::string_view(argv[1]) == "--scenario") scenario = parse_scenario(argv[2]);
    if (!scenario) {
        std::fprintf(stderr, "usage: %s --scenario nominal|unreachable|nan|stall\n", argv[0]);
        return 2;
    }

    const std::filesystem::path path = std::filesystem::path("logs") / (std::string(argv[2]) + ".csv");
    CsvWriter csv(path);
    if (!csv.is_open()) {
        std::fprintf(stderr, "cannot open %s\n", path.string().c_str());
        return 1;
    }

    if (!run_scenario(*scenario, csv)) return 1;

    if (!csv.close()) {
        std::fprintf(stderr, "writing %s failed\n", path.string().c_str());
        return 1;
    }
    std::printf("wrote %s\n", path.string().c_str());
    return 0;
}
