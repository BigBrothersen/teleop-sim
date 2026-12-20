#pragma once

#include "interfaces.hpp"
#include <cmath>
#include <random>

struct HandConfig {
    double radius = 0.06, freq = 0.25;               // m, Hz
    double tremor_amp = 0.002, tremor_freq = 10.0;   // m, Hz
    double noise_sigma = 0.0002;                     // m
    unsigned seed = 42;
};

// omega = 2*pi*freq
// x(t) = r * cos(omega*t)
// y(t) = r * sin(omega*t)

class SurgeonHand : public HandSource {
    private:
        HandConfig cfg_;
        Point hand_;
        double t_ = 0.0;
        bool engaged_ = false;
        std::mt19937 gen_;
        std::normal_distribution<double> noise_{0.0, 1.0};   // scaled by noise_sigma, which may be 0
    public :
        explicit SurgeonHand(const HandConfig &cfg) : cfg_(cfg), hand_(Point{cfg.radius, 0}), gen_(cfg.seed) {}
        bool latest(Point& hand, bool& engaged) override {
            hand = hand_;
            engaged = engaged_;
            return true;
        }
        void step(double dt) override {
            t_ += dt;
            const double intended_x = cfg_.radius * std::cos(2 * M_PI * cfg_.freq * t_);
            const double intended_y = cfg_.radius * std::sin(2 * M_PI * cfg_.freq * t_);
            const double tremor = cfg_.tremor_amp * std::sin(2 * M_PI * cfg_.tremor_freq * t_);

            const double x = intended_x + tremor + cfg_.noise_sigma * noise_(gen_);
            const double y = intended_y + tremor + cfg_.noise_sigma * noise_(gen_);
            hand_ = Point{x, y};
        }
        void set_engaged(bool on) {
            engaged_ = on;
        }
        Point intended() const {
            double intended_x = cfg_.radius * std::cos(2 * M_PI * cfg_.freq * t_);
            double intended_y = cfg_.radius * std::sin(2 * M_PI * cfg_.freq * t_);
            return Point{intended_x, intended_y};
        }
};
