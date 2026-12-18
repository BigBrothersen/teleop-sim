#pragma once
#include <algorithm>
#include <cmath>
#include <algorithm>

struct PidConfig {
    double kp, ki, kd;
    double u_min, u_max, d_alpha;
    bool anti_windup = true;
    double ff = 0.0;
};

class Pid {
    private:
        PidConfig config_;
        double skipped_dt_ = 0.0;     // s of bad readings since the last good one
        double integral_ = 0.0;
        double prev_measured_ = 0.0;
        double d_filt = 0.0;
        double last_output_ = 0.0;
        bool init_ = true;
    public:
        explicit Pid(const PidConfig &c) : config_(c) {last_output_ = c.ff;}
        void reset(double measured) {
            integral_ = 0.0;
            prev_measured_ = measured;
            d_filt = 0.0;
            init_ = true;
            skipped_dt_ = 0;
        }
        double update(const double target, const double measured, double dt) {
            
            if (dt <= 0.0 || !std::isfinite(dt)) {
                return last_output_;
            }
            if (!std::isfinite(target) || !std::isfinite(measured)) {
                skipped_dt_ += dt;
                return last_output_;
            }    

            dt += skipped_dt_;
            
            // e(t) = target - measured
            double error = target - measured;

            double p_term = config_.kp * error; 
            
            double step_integral = integral_ + error * dt;
            double i_term = config_.ki * step_integral;

            double d_term = 0.0;
            if (init_) {
                prev_measured_ = measured;
                init_ = false;
            }
            else {
                double d = -(measured - prev_measured_) / dt;
                prev_measured_ = measured;
                d_filt = config_.d_alpha * d + (1.0 - config_.d_alpha) * d_filt;
                d_term = config_.kd * d_filt;
            }

            double u_raw = p_term + i_term + d_term + config_.ff;
            double u_t = std::clamp(u_raw, config_.u_min, config_.u_max);

            if (config_.anti_windup) {
                if (!((u_raw > config_.u_max && error > 0) || (u_raw < config_.u_min && error < 0))) {
                    integral_ = step_integral;
                }
            }
            else {
                integral_ = step_integral;
            }
            skipped_dt_ = 0;
            last_output_ = u_t;
            return u_t;
        }
};