#pragma once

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
