#pragma once

#include "interfaces.hpp"

#include <array>
#include <cstddef>
struct Joint {
    // j = moment of inertia (kg * m^2): resistance for the joint
    // b = viscous friction (N * m * s / rad): drag that grows with speed
    // load = constant load torque (N * m), e.g gravity on an arm
    double j, b, load;
    double theta = 0;
    double omega = 0;

    Joint(double j_in, double b_in, double load_in) : j(j_in), b(b_in), load(load_in) {}
    void step(double u, double dt) {
        const int sub = 20;
        const double h = dt / sub;
        for (int i = 0; i < sub; i++) {
            double acc = (u - b * omega - load) / j; // acceleration at that point
            omega += acc * h; // angular velocity change
            theta += omega * h; // current angle w.r.t pivot point
        }
    }
};

// Simulated Arm
class SimArmIO : public ArmIO {
    private:
        std::array<Joint, 2> joints_;
        std::array<double, 2> torque_;
        bool brakes_ = true; 
    public:
        SimArmIO(std::array<Joint, 2> joints, std::array<double, 2> torque, bool brakes = true) : joints_(joints), torque_(torque), brakes_(brakes) {}

        bool read(Joints &measured) override {  // simulated encoder
            measured.q1 = joints_[0].theta;
            measured.q2 = joints_[1].theta;
            return true;
        }
        void write(const std::array<double, 2>& torque_nm) override {
            torque_ = torque_nm;
        }
        void set_brakes(bool engaged) override {
            brakes_ = engaged;
        }
        void step(double dt) override {
            if (brakes_) {
                for (auto &it : joints_) {
                    it.omega = 0;
                }
                return;
            }
            for (std::size_t i = 0; i < joints_.size(); i++) {
                joints_[i].step(torque_[i], dt);
            }
        }
};