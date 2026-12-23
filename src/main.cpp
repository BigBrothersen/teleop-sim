#include "arm_kinematics.hpp"
#include "csv_writer.hpp"
#include "faults.hpp"
#include "hand_source.hpp"
#include "joint_plant.hpp"
#include "logger.hpp"
#include "pipeline.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <thread>

enum class Scenario { Nominal, Unreachable, Nan, Stall };

static std::optional<Scenario> parse_scenario(std::string_view name) {
    if (name == "nominal")     return Scenario::Nominal;
    if (name == "unreachable") return Scenario::Unreachable;
    if (name == "nan")         return Scenario::Nan;
    if (name == "stall")       return Scenario::Stall;
    return std::nullopt;
}

// Simulated time: 10,000 ticks as fast as the computer can, one CSV row per cycle.
static bool run_simulated(Pipeline& pipeline, Scenario scenario, CsvWriter& csv) {
    std::uint64_t elapsed = 1;                  // ticks since the previous cycle
    for (std::uint64_t tick = 0; tick < 10000; tick += elapsed) {
        // The two timing columns stay 0: they are measured on the real 1 kHz loop only.
        csv.write(pipeline.step({tick, elapsed, 0.0, 0.0}));
        elapsed = 1;
        if (scenario == Scenario::Stall) elapsed += missed_after(tick);
    }
    return true;
}

// Real time: 10,000 cycles of the 1 kHz PeriodicLoop on a control thread, which only pushes records
// into the queue. A logger thread writes them to the CSV.
static bool run_real(Pipeline &pipeline, Scenario scenario, CsvWriter &csv) {
    SpscQueue<LogRecord, 1024> queue;
    Logger log(queue, csv);
    const std::size_t kCycles = 10000;
    bool stall = false;

    PeriodicLoop loop(std::chrono::microseconds(1000), kCycles, [&](const CycleInfo &info) {
        if (info.tick >= 5000 && scenario == Scenario::Stall && !stall) {
            stall = true;
            std::this_thread::sleep_for(std::chrono::milliseconds(9));
        }
        queue.try_push(pipeline.step(info));
    });

    std::thread logger([&]() {
        log.run();
    });
    std::thread control([&]() {
        loop.run();
        log.finish();
    });

    logger.join();
    control.join();

    loop.print_stats();
    std::printf("rows written %zu, dropped %zu\n", log.written(), queue.get_dropped());
    return true;
}

// Builds the arm, the hand and the pipeline, then runs them. Returns true when the run has finished.
// Every scenario uses the same pipeline: only the arm, the hand or the timing around it changes.
static bool run_scenario(Scenario scenario, bool real, CsvWriter& csv) {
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
    SimArmIO sim_arm({joint1, joint2}, {1.0, 1.0}, false);
    FaultyArmIO nan_arm(sim_arm);

    SurgeonHand surgeon{HandConfig{}};
    surgeon.set_engaged(true);
    FaultyHand drifting_hand(surgeon);

    ArmIO* arm = &sim_arm;
    HandSource* hand = &surgeon;
    if (scenario == Scenario::Nan) arm = &nan_arm;
    if (scenario == Scenario::Unreachable) hand = &drifting_hand;
    Pipeline pipeline(*arm, *hand, *start, cfg);

    return real ? run_real(pipeline, scenario, csv) : run_simulated(pipeline, scenario, csv);
}

int main(int argc, char** argv) {
    std::optional<Scenario> scenario;
    const bool real = argc == 4 && std::string_view(argv[3]) == "--real";
    if ((argc == 3 || real) && std::string_view(argv[1]) == "--scenario") scenario = parse_scenario(argv[2]);
    if (!scenario) {
        std::fprintf(stderr, "usage: %s --scenario nominal|unreachable|nan|stall [--real]\n", argv[0]);
        return 2;
    }

    const std::string name = std::string(argv[2]) + (real ? "_real" : "");
    const std::filesystem::path path = std::filesystem::path("logs") / (name + ".csv");
    CsvWriter csv(path);
    if (!csv.is_open()) {
        std::fprintf(stderr, "cannot open %s\n", path.string().c_str());
        return 1;
    }

    if (!run_scenario(*scenario, real, csv)) return 1;

    if (!csv.close()) {
        std::fprintf(stderr, "writing %s failed\n", path.string().c_str());
        return 1;
    }
    std::printf("wrote %s\n", path.string().c_str());
    return 0;
}
