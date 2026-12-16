#pragma once

#include "interfaces.hpp"
#include <cmath>
#include <algorithm>
#include <optional>

constexpr double radians(double x) {
    return x * (M_PI / 180.0);
}

constexpr double degrees(double x) {
    return x * (180.0 / M_PI);
}

inline double wrap_to_pi(double angle) {
    constexpr double kTwoPi = 2.0 * M_PI;
    double wrapped = std::fmod(angle + M_PI, kTwoPi);
    if (wrapped <= 0.0) {
        wrapped += kTwoPi;
    }
    return wrapped - M_PI;
}

class TwoLinkArm {
    private:
        double L1_, L2_;
    public:
        TwoLinkArm(double L1, double L2) : L1_(L1), L2_(L2) {}
        Point fk(Joints q) const {
            double x = L1_ * std::cos(q.q1) + L2_ * std::cos(q.q1 + q.q2);
            double y = L1_ * std::sin(q.q1) + L2_ * std::sin(q.q1 + q.q2);
            return Point{x, y};
        }
        std::optional<Joints> ik(Point p, Joints curr) const {
            double const x = p.x;
            double const y = p.y;
            double const L1 = L1_;
            double const L2 = L2_;

            if (!std::isfinite(curr.q1) || !std::isfinite(curr.q2)) {
                return std::nullopt;
            }
            
            // Find t2
            // cos(t2): cos θ₂ = (x² + y² − L₁² − L₂²) / (2L₁L₂)
            double cos_theta2 = (std::pow(x, 2) + std::pow(y, 2) - std::pow(L1, 2) - std::pow(L2, 2)) / (2 * L1 * L2);

            if (!(std::abs(cos_theta2) <= 1 + 1e-12)) {
                return std::nullopt;
            }

            // clamp
            cos_theta2 = std::clamp(cos_theta2, -1.0, 1.0);
            // find t2: θ₂ = atan2(±√(1 − D²), D)
            double theta2 = std::atan2(std::sqrt(1 - std::pow(cos_theta2, 2)), cos_theta2);

            double theta2_m = std::atan2(-std::sqrt(1 - std::pow(cos_theta2, 2)), cos_theta2);
            double theta1 = std::atan2(y, x) - std::atan2(L2 * std::sin(theta2), L1 + L2*std::cos(theta2));
            double theta1_m = std::atan2(y, x) - std::atan2(L2 * std::sin(theta2_m), L1 + L2 * std::cos(theta2_m));

            // Choose solution based on absolute change in radians
            double dq1 = wrap_to_pi(theta1 - curr.q1);
            double dq2 = wrap_to_pi(theta2 - curr.q2);
            double dq1_m = wrap_to_pi(theta1_m - curr.q1);
            double dq2_m = wrap_to_pi(theta2_m - curr.q2);

            double d1 = std::abs(dq1) + std::abs(dq2);
            double d2 = std::abs(dq1_m) + std::abs(dq2_m);

            Joints j1{curr.q1 + dq1, curr.q2 + dq2};
            Joints j2{curr.q1 + dq1_m, curr.q2 + dq2_m};

            return (d1 < d2) ? j1 : j2;
        }
        std::array<std::array<double, 2>, 2> jacobian(Joints q) const {
            double a = -L1_ * std::sin(q.q1) - L2_ * std::sin(q.q1 + q.q2);
            double b = -L2_ * std::sin(q.q1 + q.q2);
            double c = L1_ * std::cos (q.q1) + L2_ * std::cos(q.q1 + q.q2);
            double d = L2_ * std::cos(q.q1 + q.q2);
            std::array<double, 2> ab = {a, b};
            std::array<double, 2> cd = {c, d};
            return std::array<std::array<double, 2>, 2> {ab, cd};
        }
};