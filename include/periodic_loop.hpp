#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

struct CycleInfo {
    std::uint64_t tick;
    std::uint64_t elapsed_ticks;
    double lateness_us;
    double prev_step_us;
};

class PeriodicLoop {
    public:
        using Clock = std::chrono::steady_clock;
        using Micros = std::chrono::duration<double, std::micro>;
        using Step = std::function<void(const CycleInfo&)>;

        explicit PeriodicLoop(std::chrono::microseconds period, std::size_t max_cycles, Step step)
            : period_(period), step_(std::move(step)) {
            if (period_.count() <= 0 || max_cycles == 0) throw std::invalid_argument("bad loop config");
            lateness_us_.resize(max_cycles);       // all allocation happens here
            step_us_.resize(max_cycles);
        }
        void stop() {
            stop_.store(true);
        }
        void run() {
            auto next = Clock::now();
            while (!stop_.load() && executed_ < lateness_us_.size()) {
                std::this_thread::sleep_until(next);
                const auto wake = Clock::now();
                const auto deadline = next + period_;
                const double lateness = Micros(wake - next).count();    // How late the OS wakes the thread
                const double prev_step_us = executed_ == 0 ? 0.0 : step_us_[executed_ - 1];
                step_(CycleInfo{tick_, elapsed_, lateness, prev_step_us});

                const auto end = Clock::now();

                lateness_us_[executed_] = lateness;
                step_us_[executed_] = Micros(end - wake).count();
                executed_++;

                if (end > deadline) {
                    overruns_++;
                    const auto missed = (end - deadline) / period_ + 1;
                    next = deadline + missed * period_;
                    skipped_ += static_cast<std::size_t>(missed);
                    elapsed_ = missed + 1;
                }
                else {
                    elapsed_ = 1;
                    next = deadline;
                }
                tick_ += elapsed_;
            }
        }
        void print_stats() const {
            // not real-time: copying and sorting is fine here
            std::printf("executed %zu, overruns %zu, skipped periods %zu\n",
                        executed_, overruns_, skipped_);
            print_one("wake-up lateness", lateness_us_);
            print_one("step time       ", step_us_);
        }
        std::size_t get_executed() const {
            return executed_;
        }

    private:
        void print_one(const char* name, const std::vector<double>& v) const {
            if (executed_ == 0) return;
            std::vector<double> s(v.begin(), v.begin() + static_cast<long>(executed_));
            std::sort(s.begin(), s.end());
            double sum = 0; for (double x : s) sum += x;
            std::printf("  %s us: min %7.1f  avg %7.1f  p99 %7.1f  max %7.1f\n",
                name, s.front(), sum / s.size(), s[s.size() * 99 / 100], s.back());
        }

        const std::chrono::microseconds period_;
        const Step step_;
        std::atomic<bool> stop_{false};
        std::vector<double> lateness_us_, step_us_;
        std::size_t executed_ = 0, overruns_ = 0, skipped_ = 0;
        std::uint64_t tick_ = 0, elapsed_ = 1;
};
