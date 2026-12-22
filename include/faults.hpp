#pragma once

#include "interfaces.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

// Faults injected on purpose, always at the same time. The first two wrap an arm or a hand and change
// only what the fault affects, so the pipeline and the simulation contain no test code.

// An arm whose joint 2 sensor returns NaN on the chosen ticks, while read() still says it is fine.
class FaultyArmIO : public ArmIO {
    private:
        ArmIO& arm_;                               // the wrapped arm, owned by the caller
        std::int64_t tick_ = -1;                   // the first step() brings it to tick 0
        std::vector<std::pair<std::int64_t, std::int64_t>> bad_;   // first and last bad tick
    public:
        explicit FaultyArmIO(ArmIO& arm, std::vector<std::pair<std::int64_t, std::int64_t>> bad = {
            {3000, 3001},
            {6000, 6009},
        }) : arm_(arm), bad_(std::move(bad)) {}

        bool read(Joints& measured) override {
            const bool ok = arm_.read(measured);
            for (const auto& range : bad_) {
                if (range.first <= tick_ && tick_ <= range.second) {
                    measured.q2 = std::numeric_limits<double>::quiet_NaN();
                }
            }
            return ok;
        }
        void write(const std::array<double, 2>& torque_nm) override {
            arm_.write(torque_nm);
        }
        void set_brakes(bool engaged) override {
            arm_.set_brakes(engaged);
        }
        void step(double dt) override {
            tick_ += std::llround(dt / 0.001);
            arm_.step(dt);
        }
};

class FaultyHand : public HandSource {
    private:
        HandSource& hand_;
        double t_ = 0.0;                           // s
        double start_, end_;                       // s
        double peak_;                              // m of hand movement, a third of it at the tip
    public:
        explicit FaultyHand(HandSource& hand, double start = 3.0, double end = 7.0, double peak = 0.75)
            : hand_(hand), start_(start), end_(end), peak_(peak) {}

        bool latest(Point& hand, bool& engaged) override {
            const bool fresh = hand_.latest(hand, engaged);
            if (start_ <= t_ && t_ <= end_) {
                const double progress = (t_ - start_) / (end_ - start_);        // 0 to 1
                hand.x += peak_ * 0.5 * (1 - std::cos(2 * M_PI * progress));
            }
            return fresh;
        }
        void step(double dt) override {
            t_ += dt;
            hand_.step(dt);
        }
};


inline std::uint64_t missed_after(std::uint64_t tick) {
    return tick == 5000 ? 9 : 0;
}
