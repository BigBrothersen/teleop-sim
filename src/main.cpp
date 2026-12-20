#include "arm_kinematics.hpp"
#include "csv_writer.hpp"
#include "hand_source.hpp"
#include "joint_plant.hpp"
#include "pipeline.hpp"

#include <cstdint>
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

// Runs 10 s of simulated time, one CSV row per 1 ms cycle. Returns true when the run has finished.
static bool run_scenario(Scenario scenario, CsvWriter& csv) {
    if (scenario != Scenario::Nominal) {
        std::fprintf(stderr, "only the nominal scenario is implemented so far\n");
        return false;
    }

    // The arm starts at rest on the circle, with the torque that balances its load.
    const PipelineConfig cfg;
    const std::optional<Joints> start = TwoLinkArm(cfg.L1, cfg.L2).ik({0.37, 0.20}, {0.0, 1.0});
    if (!start) {
        std::fprintf(stderr, "the start position is out of reach\n");
        return false;
    }
    Joint joint1{0.01, 0.05, 1.0}, joint2{0.01, 0.05, 1.0};     // inertia, friction, load
    joint1.theta = start->q1;
    joint2.theta = start->q2;
    SimArmIO arm({joint1, joint2}, {1.0, 1.0}, false);

    SurgeonHand hand{HandConfig{}};
    hand.set_engaged(true);
    Pipeline pipeline(arm, hand, *start, cfg);

    for (std::uint64_t tick = 0; tick < 10000; tick++) {
        // One tick per cycle; the timing columns stay 0 because simulated time is never late.
        csv.write(pipeline.step({tick, 1, 0.0, 0.0}));
    }
    return true;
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
