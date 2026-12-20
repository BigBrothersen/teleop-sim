#pragma once

#include "interfaces.hpp"
#include "arm_kinematics.hpp"
#include <cstdint>
#include <cmath>

// The values are logged, and tools/plot_run.py depends on them.
enum class State : std::uint8_t {
    Ready,
    Following,
    Holding,
    Safehold,
};

#define ERR_NONE                    0x0
#define ERR_TARGET_UNREACHABLE      (1 << 0)
#define ERR_BAD_SENSOR_READING      (1 << 1)
#define ERR_MISSED_CYCLES           (1 << 2)
#define ERR_JOINT_LIMIT_EXCEEDED   (1 << 3)

#define JOINT_LIMIT_DEG 150

constexpr double get_rmin(double L1, double L2, double joint_limit) {
    return std::sqrt(std::pow(L1, 2) + std::pow(L2, 2) + 2 * L1 * L2 * std::cos(joint_limit));
}

struct Workspace {
    const double l1, l2;
    const double r_min;
    const double r_max;
    const double joint_limit; // rad

    // True if the target is inside the ring the arm can reach, less a margin, and inside the box.
    // There, either elbow position keeps joint 1 within about 120 degrees and joint 2 within 146.
    bool point_allowed(Point target) const {
        if (!std::isfinite(target.x) || !std::isfinite(target.y)) return false;

        const double x = target.x;
        const double y = target.y;
        const double margin = 0.02; // 2cm

        // Ring check
        const double r = std::hypot(x, y);
        if (r < r_min + margin || r > r_max - margin) return false;

        // Box check (m)
        const double x_min = 0.10, x_max = 0.50;
        const double y_min = -0.30, y_max = 0.45;
        return x >= x_min && x <= x_max && y >= y_min && y <= y_max;

        // First attempt, not used: check the exact joint limits. It allows a point if either elbow
        // position works, but the IK picks the nearest one, which may be the one that does not.
        // constexpr double tol = 1e-9;

        // Radial check
        // const double r = std::sqrt(std::pow(x, 2) + std::pow(y, 2));
        // if (r < r_min || r > r_max) return false;

        // double cos_q2 = (std::pow(x, 2) + std::pow(y, 2) - std::pow(l1, 2) - std::pow(l2, 2)) / (2 * l1 * l2);
        // // if (std::abs(cos_q2) > 1) return false;
        // cos_q2 = std::clamp(cos_q2, -1.0, 1.0);

        // const double q2_a = std::acos(cos_q2);
        // const double q2_b = -q2_a;

        // const std::array<double, 2> q2 = {q2_a, q2_b};
        // for (int i = 0; i < q2.size(); i++) {
        //     const double phi = std::atan2(y, x);
        //     const double beta = std::atan2(l2 * std::sin(q2[i]), l1 + l2 * std::cos(q2[i]));
        //     const double q1 = phi - beta;

        //     // -limit <= q1 <= limit and -limit <= q2 <= limit
        //     if ((-joint_limit - tol <= q1 && q1 <= joint_limit + tol) && (-joint_limit - tol <= q2[i] && q2[i] <= joint_limit + tol)) return true;
        // }
        // return false;
    }
    Workspace(double L1, double L2, double limit) : l1(L1), l2(L2), r_min(get_rmin(L1, L2, limit)), r_max(L1 + L2), joint_limit(limit) {}
};

class SafetyMonitor {
    private:
        State state_ = State::Ready;
        std::uint8_t flags_ = ERR_NONE;
        bool brakes_ = false;
        unsigned int bad_read_count_ = 0;
    public:
        SafetyMonitor() = default;

        State state() const {
            return state_;
        }

        std::uint8_t flags() const {
            return flags_;
        }

        bool brakes_needed() const {
            return brakes_;
        }
        
        void check_cycle(bool read_ok, std::uint64_t elapsed_ticks, Joints q) {
            flags_ = ERR_NONE; 
            if (!read_ok) {
                flags_ |= ERR_BAD_SENSOR_READING;
                bad_read_count_++;
            } 
            else {
                bad_read_count_ = 0;
            }

            if (elapsed_ticks > 3) {
                flags_ |= ERR_MISSED_CYCLES;
            }

            if (read_ok && (std::abs(q.q1) > radians(JOINT_LIMIT_DEG) || std::abs(q.q2) > radians(JOINT_LIMIT_DEG))) {
                flags_ |= ERR_JOINT_LIMIT_EXCEEDED;
            }

            if (bad_read_count_ > 3 || (flags_ & (ERR_MISSED_CYCLES | ERR_JOINT_LIMIT_EXCEEDED))) {
                state_ = State::Safehold;
            }

            if (state_ == State::Safehold && bad_read_count_ > 3) {
                brakes_ = true;
            }
        }

        void pedal_released() {
            if (state_ != State::Safehold) state_ = State::Ready;
        }

        void engaged() {
            if (state_ == State::Ready) state_ = State::Following;
        }

        void target_result(bool ok) {
            if (state_ != State::Following && state_ != State::Holding) return;
            state_ = ok ? State::Following : State::Holding;
            if (!ok && bad_read_count_ == 0) flags_ |= ERR_TARGET_UNREACHABLE;
        }

        bool reset(bool pedal) {
            
            if (state_ != State::Safehold) return false;
            if (flags_ & ERR_BAD_SENSOR_READING || flags_ & ERR_JOINT_LIMIT_EXCEEDED || pedal) {
                return false;
            }
            else {
                state_ = State::Ready;
                brakes_ = false;
                return true;
            }
            
        }
};