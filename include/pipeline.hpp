#pragma once

#include "teleop_mapper.hpp"
#include "arm_kinematics.hpp"
#include "pid.hpp"
#include "periodic_loop.hpp"
#include "spsc_queue.hpp"
#include "filters.hpp"
#include "interfaces.hpp"
#include "hand_source.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>

// The values are logged, and tools/plot_run.py depends on them.
enum class State : std::uint8_t {
    Ready,
    Following,
    Holding,
    Safehold,
};

struct PipelineConfig {
    double L1 = 0.30, L2 = 0.25;                 // m
    double scale = 1.0 / 3.0;                    // 3 cm of hand movement is 1 cm at the tip
    PidConfig pid{20, 200, 0.6, -3, 3, 0.1, true, 1.0};  // both joints: kp, ki, kd, u_min, u_max, d_alpha, anti_windup, ff
};

class Pipeline {
    private:
        static constexpr double kTick = 0.001;                  // s
        static constexpr double kMaxJointSpeed = 3.0;           // rad/s
        static constexpr double kJointLimit = radians(150.0);   // rad, both directions
        static constexpr double kNan = std::numeric_limits<double>::quiet_NaN();

        ArmIO &io_;
        HandSource &hand_;
        TwoLinkArm arm_;
        TeleopMapper mapper_;
        Pid pid1_, pid2_;
        Joints cmd_;
        State state_ = State::Ready;
        bool pedal_ = false;                    // kept between cycles: no fresh data is not a release

        static double move_command(double cmd, double goal, double dt) {
            const double max_move = kMaxJointSpeed * dt;
            cmd += std::clamp(goal - cmd, -max_move, max_move);
            return std::clamp(cmd, -kJointLimit, kJointLimit);
        }
    public:
        Pipeline(ArmIO &io, HandSource &hand, Joints start, const PipelineConfig &cfg = {})
            : io_(io), hand_(hand), arm_(cfg.L1, cfg.L2), mapper_(cfg.scale),
              pid1_(cfg.pid), pid2_(cfg.pid), cmd_(start) {}

        LogRecord step(const CycleInfo &info) {
            // 1. Advance the simulation and read the sensors
            const double dt = static_cast<double>(info.elapsed_ticks) * kTick;
            io_.step(dt);
            hand_.step(dt);

            Joints q{kNan, kNan};
            const bool read_ok = io_.read(q);
            if (!read_ok) q = {kNan, kNan};     // never use or log a value the sensor called invalid

            Point hand{kNan, kNan};             // the mapper ignores NaN if there is no hand data
            if (!hand_.latest(hand, pedal_)) hand = {kNan, kNan};

            const Point tip = arm_.fk(q);
            MapperOutput m{{kNan, kNan}, {kNan, kNan}};     // logged as NaN while there is no target

            // 2. Pedal and state
            if (state_ != State::Safehold) {
                if (!pedal_) {
                    state_ = State::Ready;
                } else if (state_ == State::Ready && mapper_.engage(hand, tip)) {
                    state_ = State::Following;
                }
            }

            // Ready and Safehold skip this block, so the PID keeps holding the last command
            if (state_ == State::Following || state_ == State::Holding) {
                // 3-4. Scale and filter
                m = mapper_.update(hand);

                // 5. Workspace check: milestone 3

                // 6. Inverse kinematics
                const std::optional<Joints> goal = arm_.ik(m.target, q);
                state_ = goal ? State::Following : State::Holding;

                // 7. Limit the speed and the range of the command
                if (goal) {
                    cmd_.q1 = move_command(cmd_.q1, goal->q1, dt);
                    cmd_.q2 = move_command(cmd_.q2, goal->q2, dt);
                }
            }

            // 8-9. PID in every state, then send the torque
            const std::array<double, 2> torque = {pid1_.update(cmd_.q1, q.q1, dt), pid2_.update(cmd_.q2, q.q2, dt)};
            io_.write(torque);

            // 10. Log
            return make_log(info, hand, m, tip, q, torque);
        }

    private:
        LogRecord make_log(const CycleInfo &info, Point hand, const MapperOutput &m, Point tip,
                           Joints q, const std::array<double, 2> &torque) const {
            LogRecord log{};
            log.tick = info.tick;
            log.hand_x = hand.x;
            log.hand_y = hand.y;
            log.raw_x = m.raw.x;
            log.raw_y = m.raw.y;
            log.target_x = m.target.x;
            log.target_y = m.target.y;
            log.tip_x = tip.x;
            log.tip_y = tip.y;
            log.q1 = q.q1;
            log.q2 = q.q2;
            log.q1_cmd = cmd_.q1;
            log.q2_cmd = cmd_.q2;
            log.tau1 = torque[0];
            log.tau2 = torque[1];
            log.lateness_us = info.lateness_us;
            log.prev_step_us = info.prev_step_us;
            log.state = static_cast<std::uint8_t>(state_);
            return log;
        }
};
