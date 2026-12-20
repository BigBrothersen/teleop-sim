#include "check.hpp"
#include "interfaces.hpp"
#include "arm_kinematics.hpp"
#include "joint_plant.hpp"
#include "pid.hpp"
#include "filters.hpp"
#include "spsc_queue.hpp"
#include "periodic_loop.hpp"
#include "hand_source.hpp"
#include "csv_writer.hpp"
#include "teleop_mapper.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();

static std::mt19937 gen(42);   // fixed seed, so a failure can be reproduced

// ---------------------------------------------------------------- harness

// A NaN must never count as close to anything.
static void test_near_rejects_nan() {
    CHECK(check::near(1.0, 1.0 + 1e-10, 1e-9));
    CHECK(!check::near(1.0, 1.1, 1e-9));
    CHECK(!check::near(kNan, 1.0, 1e9));
    CHECK(!check::near(1.0, kNan, 1e9));
}

// ---------------------------------------------------------------- TwoLinkArm

static Point random_reachable_point(double L1, double L2) {
    std::uniform_real_distribution<double> angle_dist(-M_PI, M_PI);

    const double theta1 = angle_dist(gen);
    const double theta2 = angle_dist(gen);

    const double x = L1 * std::cos(theta1) + L2 * std::cos(theta1 + theta2);
    const double y = L1 * std::sin(theta1) + L2 * std::sin(theta1 + theta2);

    return Point{x, y};
}

static void test_round_trip() {
    const double l1 = 0.3;
    const double l2 = 0.25;
    TwoLinkArm tla(l1, l2);
    Joints curr{radians(70), radians(-40)};
    for (int i = 0; i < 1000; i++) {
        Point p = random_reachable_point(l1, l2);
        std::optional<Joints> q = tla.ik(p, curr);
        CHECK(q.has_value());  // p was generated from valid joints, so it must be reachable
        if (!q) return;
        Point p2 = tla.fk(*q);
        CHECK_NEAR(p.x, p2.x, 1e-9);
        CHECK_NEAR(p.y, p2.y, 1e-9);
        curr = *q;  // next IK call picks the solution closest to where the arm is now
    }
}

// Joint 1 crosses 180 degrees in small steps, once for each elbow solution.
static void test_continuity() {
    TwoLinkArm tla(0.3, 0.25);
    const int num_steps = 200;
    constexpr double step_deg = 0.1;
    constexpr double step_rad = radians(step_deg);

    for (double q2_deg : {40.0, -40.0}) {
        Joints curr{radians(170), radians(q2_deg)};
        for (int i = 1; i <= num_steps; i++) {
            Joints exp_point{radians(170 + i * step_deg), radians(q2_deg)};
            Point target = tla.fk(exp_point);

            const auto q = tla.ik(target, curr);
            CHECK(q.has_value());
            if (!q) return;

            Joints next = *q;
            double dq1 = std::abs(next.q1 - curr.q1);
            double dq2 = std::abs(next.q2 - curr.q2);

            CHECK(dq1 <= step_rad + radians(1e-6));
            CHECK(dq2 <= step_rad + radians(1e-6));

            curr = next;
        }
    }
}

static void test_guard() {
    TwoLinkArm tla(0.3, 0.25);
    const Joints curr{radians(170), radians(40)};

    // unreachable: far away, the hole in the middle, just past full reach
    CHECK(!tla.ik(Point{1000, 1000}, curr));
    CHECK(!tla.ik(Point{-1000, -1000}, curr));
    CHECK(!tla.ik(Point{0, 0}, curr));
    CHECK(!tla.ik(Point{0.551, 0}, curr));

    // non-finite target
    CHECK(!tla.ik(Point{kNan, 1000}, curr));
    CHECK(!tla.ik(Point{kInf, 1000}, curr));

    // non-finite current joints, in either joint
    const Point p = random_reachable_point(0.3, 0.25);
    CHECK(!tla.ik(p, Joints{kNan, radians(40)}));
    CHECK(!tla.ik(p, Joints{kInf, radians(40)}));
    CHECK(!tla.ik(p, Joints{radians(40), kNan}));
    CHECK(!tla.ik(p, Joints{radians(40), kInf}));
}

static void test_jacobian() {
    const double h = 1e-6;
    TwoLinkArm tla(0.3, 0.25);

    const double tol = 1e-5;

    std::uniform_real_distribution<double> angle_dist(-M_PI, M_PI);
    for (int i = 0; i < 1000; i++) {
        Joints q{angle_dist(gen), angle_dist(gen)};
        Point p0 = tla.fk(q);
        auto J = tla.jacobian(q);

        // Column 0: nudge q1
        Point p1 = tla.fk(Joints{q.q1 + h, q.q2});
        double dx_dq1 = (p1.x - p0.x) / h;
        double dy_dq1 = (p1.y - p0.y) / h;
        CHECK_NEAR(J[0][0], dx_dq1, tol);
        CHECK_NEAR(J[1][0], dy_dq1, tol);

        // Column 1: nudge q2
        Point p2 = tla.fk(Joints{q.q1, q.q2 + h});
        double dx_dq2 = (p2.x - p0.x) / h;
        double dy_dq2 = (p2.y - p0.y) / h;
        CHECK_NEAR(J[0][1], dx_dq2, tol);
        CHECK_NEAR(J[1][1], dy_dq2, tol);
    }
}

// ---------------------------------------------------------------- Pid

constexpr double dt = 0.001;     // 1 kHz
constexpr double kTol = 1e-9;
const PidConfig base{20, 200, 0.6, -3, 3, 1.0, true};   // kp, ki, kd, u_min, u_max, d_alpha, anti_windup (ff = 0)

struct StepResult {
    double peak;        // highest position as a fraction of the step (1.0 = on target)
    double overshoot;   // peak - 1, never negative
    bool settled;       // inside the 2% band at the end of the run
    double t_settle;    // s, after which the joint stays inside the 2% band
    double ss_err;      // rad, mean error over the last 10% of the run

    void print() const {
        std::printf("peak       = %.4f\n", peak);
        std::printf("overshoot  = %.2f %%\n", 100.0 * overshoot);
        if (settled) std::printf("settling   = %.3f s (2%% band)\n", t_settle);
        else         std::printf("settling   = not settled\n");
        std::printf("ss error   = %.5f rad\n", ss_err);
    }
};

// Steps a joint from 0 to target_rad for `steps` cycles. During the first
// `blocked_steps` cycles the PID runs but the joint cannot move.
static StepResult run_step(const PidConfig& pc, double target_rad, int steps, int blocked_steps = 0) {
    Joint joint(0.01, 0.05, 1.0);   // kJ, kB, load
    Pid pid(pc);

    const double theta_0 = joint.theta;
    const double span = target_rad - theta_0;
    const double band = 0.02 * std::abs(span);
    const int ss_window = steps / 10;

    double peak = 0.0;
    double ss_sum = 0.0;
    int last_outside = -1;

    for (int step = 0; step < steps; step++) {
        const double u = pid.update(target_rad, joint.theta, dt);
        if (step >= blocked_steps) joint.step(u, dt);

        peak = std::max(peak, (joint.theta - theta_0) / span);   // 0 = start, 1 = target
        if (std::abs(target_rad - joint.theta) > band) last_outside = step;
        if (step >= steps - ss_window) ss_sum += target_rad - joint.theta;
    }

    return StepResult{peak, std::max(0.0, peak - 1.0), last_outside < steps - 1,
                      (last_outside + 1) * dt, ss_sum / ss_window};
}

// 1 rad step. The exercise code measured 7.76% overshoot, settling in 238 ms.
static void test_pid_step_response() {
    const StepResult r = run_step(base, 1.0, 2000);
    CHECK(r.overshoot <= 0.09);
    CHECK(r.t_settle < 0.260);
}

// Joint blocked for 1 s, then released. The exercise code peaked at 1.08.
static void test_pid_anti_windup() {
    CHECK(run_step(base, 1.0, 3000, 1000).peak < 1.2);
}

// The same without anti-windup peaks at 12.11, which shows the test above can fail.
static void test_pid_windup_without_guard() {
    PidConfig c = base;
    c.anti_windup = false;
    CHECK(run_step(c, 1.0, 3000, 1000).peak > 1.2);
}

static void test_pid_bad_measured() {
    Pid pid(base);
    CHECK_NEAR(pid.update(0.1, 0, dt), 2.02, kTol);
    CHECK_NEAR(pid.update(0.1, kNan, dt), 2.02, kTol);   // hold the last output
    CHECK_NEAR(pid.update(0.1, 0, dt), 2.06, kTol);      // the skipped 1 ms is integrated too
}

static void test_pid_bad_target() {
    Pid pid(base);
    CHECK_NEAR(pid.update(0.1, 0, dt), 2.02, kTol);
    CHECK_NEAR(pid.update(kNan, 0, dt), 2.02, kTol);
    CHECK_NEAR(pid.update(kInf, 0, dt), 2.02, kTol);
    CHECK_NEAR(pid.update(0.1, 0, dt), 2.08, kTol);      // two skipped 1 ms cycles
}

// A bad dt says nothing about elapsed time, so it adds none.
static void test_pid_bad_dt() {
    Pid pid(base);
    CHECK_NEAR(pid.update(0.1, 0, dt), 2.02, kTol);
    CHECK_NEAR(pid.update(0.1, 0, 0), 2.02, kTol);
    CHECK_NEAR(pid.update(0.1, 0, kInf), 2.02, kTol);
    CHECK_NEAR(pid.update(0.1, 0, kNan), 2.02, kTol);
    CHECK_NEAR(pid.update(0.1, 0, -0.001), 2.02, kTol);
    CHECK_NEAR(pid.update(0.1, 0, dt), 2.04, kTol);
}

// No output yet: hold the feedforward torque, not 0, so a loaded arm does not drop.
static void test_pid_first_call_bad() {
    PidConfig c = base;
    c.ff = 1.0;
    Pid pid(c);
    CHECK_NEAR(pid.update(0.1, kNan, dt), 1.0, kTol);
}

// After 2 bad readings, D must divide by the 3 ms since the last good one, not 1 ms.
static void test_pid_nan_gap_derivative() {
    const double speed = 0.3;   // rad/s
    Pid pid(base);

    for (int k = 0; k < 10; ++k) {
        const double pos = speed * k * dt;                       // joint moves at a steady 0.3 rad/s
        const bool bad = (k == 6 || k == 7);                     // sensor drops out for 2 cycles
        const double u = pid.update(pos, bad ? kNan : pos, dt);  // target = position, so P and I stay 0
        if (k == 0) CHECK_NEAR(u, 0.0, kTol);                    // first call: no previous reading, no D
        else        CHECK_NEAR(u, -0.18, kTol);                  // D = -kd * speed = -0.6 * 0.3
    }
}

static void test_pid_d_filter() {
    PidConfig c = base;
    c.d_alpha = 0.1;
    Pid pid(c);

    pid.update(0, 0, dt);
    CHECK_NEAR(pid.update(0, 0.001, dt), -0.0802, kTol);
    CHECK_NEAR(pid.update(0, 0.001, dt), -0.0744, kTol);
}

static void test_pid_reset() {
    Pid pid(base);
    for (int i = 0; i < 100; i++) {
        pid.update(0.1, 0, dt);
    }
    pid.reset(0.5);
    CHECK_NEAR(pid.update(0.5, 0.5, dt), 0.0, kTol);
}

static void test_pid_feedforward() {
    PidConfig c(base);
    c.ff = 1.0;
    Pid pid(c);
    CHECK_NEAR(pid.update(0, 0, dt), 1.0, kTol);
}

static void test_pid_stall_time() {
    Pid pid(base);
    pid.update(0.1, 0, dt);
    pid.update(0.1, kNan, 0.010);
    CHECK_NEAR(pid.update(0.1, 0, dt), 2.24, kTol);
}

const int window_size = 100;
const double alpha = 1 - std::exp(-2 * M_PI * 5 * 0.001);

static void test_filter_moving_average() {
    MovingAverage<window_size> moving_avg;
    for (int i = 0; i < 1000; i++) {
        CHECK(moving_avg.update(2.5) == 2.5);
    }
}

static void test_filter_cancel_tremor() {
    MovingAverage<100> ma;
    double peak = 0.0;
    for (int k = 0; k < 1000; k++) {
        const double y = ma.update(std::sin(2 * M_PI * 10 * k * 0.001));
        if (k >= 99) peak = std::max(peak, std::abs(y));   // skip the fill phase
    }
    CHECK(peak < 1e-9);
}

static void test_filter_cancel_tremor2() {
    MovingAverage<100> ma;
    double peak = 0.0;
    for (int k = 0; k < 1000; k++) {
        const double y = ma.update(std::sin(2 * M_PI * 8 * k * 0.001));
        if (k >= 500) peak = std::max(peak, std::abs(y));   // skip the fill phase
    }
    CHECK_NEAR(peak, 0.234, 0.005);

    peak = 0.0;
    for (int k = 0; k < 1000; k++) {
        const double y = ma.update(std::sin(2 * M_PI * 12 * k * 0.001));
        if (k >= 500) peak = std::max(peak, std::abs(y));   // skip the fill phase
    }
    CHECK_NEAR(peak, 0.156, 0.005);
}

static void test_ramp() {
    MovingAverage<100> ma;
    for (int k = 0; k < 1000; k++) {
        const double y = ma.update(k);
        if (k >= 99) CHECK(y == k - 49.5);
    }
}

static void test_filter_reset() {
    MovingAverage<100> used, fresh;
    for (int k = 0; k < 150; k++) used.update(k);
    used.reset();
    for (int k = 0; k < 150; k++)
        CHECK_NEAR(used.update(k), fresh.update(k), kTol);

    LowPassFilter ema(alpha);
    CHECK_NEAR(ema.update(5), 5, kTol);
    ema.reset();
    CHECK_NEAR(ema.update(2.5), 2.5, kTol);
}

static void test_filter_ema_10hz() {
    LowPassFilter ema(alpha);
    double peak = 0.0;
    for (int k = 0; k < 2000; k++) {
        const double x = std::sin(2 * M_PI * 10 * k * 0.001);
        const double y = ema.update(x);
        if (k >= 1500) peak = std::max(peak, std::abs(y));
    }
    CHECK_NEAR(peak, 0.447, 0.005);
}

static void test_filter_first_sample() {
    LowPassFilter ema(0.0309);
    CHECK_NEAR(ema.update(2.5), 2.5, kTol);
}

static void test_spsc_pop_from_empty() {
    SpscQueue<int, 8> q;
    int a = 0;
    CHECK(q.try_pop(a) == false);
}

static void test_spsc_full() {
    SpscQueue<int, 8> q;
    for (int i = 0; i < 8; i++) {
        q.try_push(1);
    }
    CHECK(q.try_push(1) == false);
}

static void test_spsc_fifo() {
    SpscQueue<int, 8> q;
    for (int i = 0; i < 8; i++) {
        q.try_push(i);
    }
    for (int i = 0; i < 8; i++) {
        int res = 0;
        CHECK(q.try_pop(res) == true);
        CHECK(res == i);
    }
}

static void test_spsc_wraparound() {
    SpscQueue<int, 8> q;
    for (int i = 0; i < 1000; i++) {
        q.try_push(i);
        int res = 0;
        CHECK(q.try_pop(res) == true);
        CHECK(res == i);
    }
}

static void test_spsc_threads() {
    constexpr int kCount = 1'000'000;
    SpscQueue<int, 64> q;
    std::atomic<bool> done{false};

    std::thread producer([&q, &done]() {
        for (int i = 0; i < kCount; ++i) {
            q.try_push(i);  // drops if full
        }
        done.store(true, std::memory_order_release);
    });

    std::thread reader([&q, &done]() {
        int old_val = -1;
        bool has_prev = false;
        std::size_t popped = 0;

        auto consume_remaining = [&]() {
            int a = 0;
            while (q.try_pop(a)) {
                if (has_prev) {
                    CHECK(a > old_val);
                }
                old_val = a;
                has_prev = true;
                ++popped;
            }
        };

        while (!done.load(std::memory_order_acquire)) {
            consume_remaining();
        }
        consume_remaining();

        const std::size_t received = q.get_received();
        const std::size_t dropped = q.get_dropped();

        CHECK(popped == received);
        CHECK(received + dropped == kCount);
    });

    producer.join();
    reader.join();
}

static void test_periodic_loop_normal_run() {
    constexpr std::size_t kCycles = 100;
    std::vector<CycleInfo> log;
    log.reserve(kCycles);

    PeriodicLoop control(std::chrono::microseconds(1000), kCycles,
        [&](const CycleInfo& c) {
            log.push_back(c);
        }
    );

    control.run();

    // Check first cycle record
    CHECK(log[0].tick == 0 && log[0].elapsed_ticks == 1 && log[0].prev_step_us == 0);
    std::uint64_t prev_tick = log[0].tick;
    for (std::size_t i = 1; i < log.size(); i++) {
        CHECK(log[i].elapsed_ticks + prev_tick == log[i].tick);
        prev_tick = log[i].tick;
    }
    CHECK(log.size() == kCycles);
}

static void test_periodic_loop_stall() {
    constexpr std::size_t kCycles = 100;
    std::vector<CycleInfo> log;
    log.reserve(kCycles);
    int count = 0;
    PeriodicLoop control(std::chrono::microseconds(1000), kCycles,
        [&](const CycleInfo& c) {
            if (count == 50) std::this_thread::sleep_for(std::chrono::milliseconds(9));
            log.push_back(c);
            count++;
        }
    );

    control.run();

    // Check first cycle record
    CHECK(log[0].tick == 0 && log[0].elapsed_ticks == 1 && log[0].prev_step_us == 0);
    std::uint64_t prev_tick = log[0].tick;
    for (std::size_t i = 1; i < log.size(); i++) {
        CHECK(log[i].elapsed_ticks + prev_tick == log[i].tick);
        prev_tick = log[i].tick;
    }
    CHECK(log.size() == kCycles);
    if (log.size() != kCycles) return;   // log[51] must exist
    CHECK(log[51].elapsed_ticks >= 10);
    CHECK(log[51].prev_step_us >= 9000);
}

static void test_periodic_loop_stop() {
    constexpr std::size_t kCycles = 100000;
    PeriodicLoop control(std::chrono::microseconds(1000), kCycles,
        [](const CycleInfo&) {});

    std::thread control_thread([&] {
        control.run();
    });

    std::thread stopper([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        control.stop();
    });

    control_thread.join();
    stopper.join();
    CHECK(control.get_executed() > 0 && control.get_executed() < kCycles);
}

static void test_periodic_loop_bad_config() {
    try {
        PeriodicLoop control(std::chrono::microseconds(0), 100,
            [](const CycleInfo&) {});
        CHECK(false);
    }
    catch (const std::invalid_argument&) {
        CHECK(true);
    }
    catch (...) {
        CHECK(false);
    }

    try {
        PeriodicLoop control(std::chrono::microseconds(1000), 0,
            [](const CycleInfo&) {});
        CHECK(false);
    }
    catch (const std::invalid_argument&) {
        CHECK(true);
    }
    catch (...) {
        CHECK(false);
    }
}

constexpr double kJ = 0.01;
constexpr double kB = 0.05;
constexpr double kLoad = 1.0;

static void test_simarm_under_load() {
    std::array<Joint, 2> joints = {Joint{kJ, kB, kLoad}, Joint{kJ, kB, kLoad}};
    std::array<double, 2> torque = {0, 0};
    SimArmIO arm(joints, torque, false);
    std::size_t kCycles = 1000;
    arm.write(std::array<double, 2> {kLoad, kLoad});
    while(kCycles--) {
        arm.step(dt);
    }
    Joints curr;
    arm.read(curr);
    CHECK(curr.q1 == joints[0].theta);
    CHECK(curr.q2 == joints[1].theta);
}

static void test_simarm_brake() {
    std::array<Joint, 2> joints = {Joint{kJ, kB, kLoad}, Joint{kJ, kB, kLoad}};
    std::array<double, 2> torque = {0, 0};
    SimArmIO arm(joints, torque, false);
    std::size_t kCycles = 1000;
    arm.set_brakes(true);
    arm.write(std::array<double, 2> {5.0, 5.0});
    while(kCycles--) {
        arm.step(dt);
    }
    Joints curr;
    arm.read(curr);
    CHECK(curr.q1 == joints[0].theta);
    CHECK(curr.q2 == joints[1].theta);
}

static void test_simarm_brake_release() {
    std::array<Joint, 2> joints = {Joint{kJ, kB, kLoad}, Joint{kJ, kB, kLoad}};
    std::array<double, 2> torque = {0, 0};
    SimArmIO arm(joints, torque, false);
    arm.write(std::array<double, 2> {2.0, 2.0});
    arm.step(0.1);

    arm.set_brakes(true);
    arm.step(0.1);

    Joints brake;
    arm.read(brake);

    arm.set_brakes(false);
    arm.write(std::array<double, 2> {1.0, 1.0});
    arm.step(0.1);

    Joints curr;
    arm.read(curr);

    CHECK(curr.q1 == brake.q1);
    CHECK(curr.q2 == brake.q2);
}

static void test_simarm_equal() {
    std::array<Joint, 2> joints = {Joint{kJ, kB, kLoad}, Joint{kJ, kB, kLoad}};
    std::array<double, 2> torque = {0, 0};
    SimArmIO arm1(joints, torque, false);
    SimArmIO arm2(joints, torque, false);

    arm1.write(std::array<double, 2> {2.0, 2.0});
    arm2.write(std::array<double, 2> {2.0, 2.0});

    arm1.step(0.01);
    
    for (int i = 0; i < 10; i++) arm2.step(0.001);

    Joints a1, a2;
    arm1.read(a1);
    arm2.read(a2);

    CHECK_NEAR(a1.q1, a2.q1, 5e-4);
    CHECK_NEAR(a1.q2, a2.q2, 5e-4);
}

static void test_simarm_joints_independent() {
    Joint j1{kJ, kB, kLoad}, j2{kJ, kB, kLoad};
    j1.theta = 0.3;
    j2.theta = -0.5;
    SimArmIO arm({j1, j2}, {0.0, 0.0}, false);
    arm.write({2.0, 0.5});          // joint 1 above its load, joint 2 below
    arm.step(0.1);

    Joints q{};
    CHECK(arm.read(q));
    CHECK(q.q1 > 0.3);              // pushed up
    CHECK(q.q2 < -0.5);             // load wins, falls
}

static void test_handsim_seed() {
    HandConfig cfg;
    SurgeonHand hand1(cfg);
    SurgeonHand hand2(cfg);

    const double sec = 4;
    const int cycles = sec / dt;

    for (int i = 0; i < cycles; i++) {
        Point p1, p2;
        bool e1, e2;
        hand1.latest(p1, e1);
        hand2.latest(p2, e2);

        CHECK_NEAR(p1.x, p2.x, kTol);
        CHECK_NEAR(p1.y, p2.y, kTol);
        CHECK(e1 == e2);

        hand1.step(dt);
        hand2.step(dt);
    }
}

static void test_handsim_latest() {
    HandConfig cfg;
    SurgeonHand hand(cfg);

    for (int i = 0; i < 4; i++) {
        Point p1, p2;
        bool e1, e2;
        hand.latest(p1, e1);
        hand.latest(p2, e2);
        CHECK(p1.x == p2.x);
        CHECK(p1.y == p2.y);
        CHECK(e1 == e2);
        hand.step(1);
    }
}

static void test_handsim_circle() {
    HandConfig cfg;
    cfg.tremor_amp = 0;
    cfg.noise_sigma = 0;
    SurgeonHand hand(cfg);

    Point p{};
    bool e = false;
    for (int i = 1; i <= 4000; i++) {
        hand.step(dt);
        hand.latest(p, e);
        CHECK_NEAR(std::hypot(p.x, p.y), cfg.radius, kTol);
        if (i == 1000) {                       // a quarter lap after 1 s
            CHECK_NEAR(p.x, 0.0, kTol);
            CHECK_NEAR(p.y, cfg.radius, kTol);
        }
    }
    CHECK_NEAR(p.x, cfg.radius, kTol);         // a full lap after 4 s
    CHECK_NEAR(p.y, 0.0, kTol);
}

static void test_handsim_same_point() {
    HandConfig cfg;
    cfg.noise_sigma = 0;

    SurgeonHand hand1(cfg);
    SurgeonHand hand2(cfg);

    hand1.step(0.01);
    for (int i = 0; i < 10; i++) hand2.step(0.001);

    Point p1, p2;
    bool e1, e2;
    hand1.latest(p1, e1);
    hand2.latest(p2, e2);
    CHECK_NEAR(p1.x, p2.x, kTol);
    CHECK_NEAR(p1.y, p2.y, kTol);
    CHECK(e1 == e2);
}

static void test_handsim_compare() {
    HandConfig cfg;
    cfg.noise_sigma = 0;
    SurgeonHand hand(cfg);

    double peak_x = 0.0, peak_y = 0.0;
    for (int i = 0; i < 4000; i++) {
        hand.step(dt);
        Point p{};
        bool e = false;
        hand.latest(p, e);
        const Point want = hand.intended();
        peak_x = std::max(peak_x, std::abs(p.x - want.x));
        peak_y = std::max(peak_y, std::abs(p.y - want.y));
    }
    CHECK_NEAR(peak_x, cfg.tremor_amp, 1e-6);
    CHECK_NEAR(peak_y, cfg.tremor_amp, 1e-6);
}

constexpr double ratio = 1.0 / 3.0; // for every 3cm hand movement 1cm tip movement
constexpr double map_tol = 1e-12;

static void test_mapper_no_jump() {
    TeleopMapper m(ratio);
    CHECK(m.engage({0.06, 0.03}, {0.37, 0.20}));
    MapperOutput res = m.update({0.06, 0.03});
    CHECK_NEAR(res.raw.x, 0.37, map_tol);
    CHECK_NEAR(res.raw.y, 0.20, map_tol);
    CHECK_NEAR(res.target.x, 0.37, map_tol);
    CHECK_NEAR(res.target.y, 0.20, map_tol);
}

static void test_mapper_scale() {
    TeleopMapper m(ratio);
    CHECK(m.engage({0.1, 0.3}, {0.4, 0.5}));
    m.update({0.1, 0.3});
    MapperOutput res = m.update({0.4, 0.9});
    CHECK_NEAR(res.raw.x, 0.5, map_tol);
    CHECK_NEAR(res.raw.y, 0.7, map_tol);
    CHECK_NEAR(res.target.x, 0.45, map_tol);
    CHECK_NEAR(res.target.y, 0.6, map_tol);

    CHECK(m.engage({0.06, 0.03}, {0.37, 0.20}));
    res = m.update({0.06, 0.03});
    res = m.update({0.09, -0.03});
    CHECK_NEAR(res.raw.x, 0.38, map_tol);
    CHECK_NEAR(res.raw.y, 0.18, map_tol);
    CHECK_NEAR(res.target.x, 0.375, map_tol);
    CHECK_NEAR(res.target.y, 0.19, map_tol);

    for (int i = 0 ; i < 99; i++) res = m.update({0.09, -0.03});
    CHECK_NEAR(res.target.x, 0.38, map_tol);
    CHECK_NEAR(res.target.y, 0.18, map_tol);
}

static void test_mapper_reengage() {
    TeleopMapper m(ratio);
    CHECK(m.engage({0.06, 0}, {0.37, 0.2}));
    MapperOutput res;
    for (int i = 0; i < 100; i++) res = m.update({0.06, 0});
    CHECK(m.engage({0.16, 0.1}, {0.38, 0.22}));
    res = m.update({0.16, 0.1});
    CHECK_NEAR(res.target.x, 0.38, map_tol);
    CHECK_NEAR(res.target.y, 0.22, map_tol);
}

static void test_mapper_bad_hand() {
    TeleopMapper m(ratio);
    MapperOutput res;
    CHECK(m.engage({0.06, 0}, {0.37, 0.2}));
    m.update({0.06, 0});
    res = m.update({0.09, 0.03});

    res = m.update({kInf, 0.03});
    res = m.update({0.09, kInf});
    res = m.update({kNan, 0.03});
    res = m.update({0.09, kNan});


    CHECK_NEAR(res.raw.x, 0.38, map_tol);
    CHECK_NEAR(res.raw.y, 0.21, map_tol);
    CHECK_NEAR(res.target.x, 0.375, map_tol);
    CHECK_NEAR(res.target.y, 0.205, map_tol);

    res = m.update({0.09, 0.03});
    CHECK_NEAR(res.target.x, 0.37 + 0.02/3, map_tol);
    CHECK_NEAR(res.target.y, 0.2 + 0.02/3, map_tol);
}

static void test_mapper_bad_engage() {
    TeleopMapper m(ratio);
    CHECK(m.engage({0.06, 0}, {0.37, 0.20}));
    CHECK(m.engage({kNan, 0}, {0.37, 0.20}) == false);
    CHECK(m.engage({0.06, kNan}, {0.37, 0.20}) == false);
    CHECK(m.engage({0.06, 0}, {kNan, 0.20}) == false);
    CHECK(m.engage({0.06, 0}, {0.37, kNan}) == false);

    const MapperOutput res = m.update({0.06, 0});
    CHECK_NEAR(res.target.x, 0.37, map_tol);
    CHECK_NEAR(res.target.y, 0.20, map_tol);
}

static void test_mapper_tremor() {
    TeleopMapper m(ratio);
    MapperOutput res;
    CHECK(m.engage({0, 0}, {0.37, 0.20}));
    double peak_raw_x = 0.0;
    double peak_target_x = 0.0;
    double peak_target_y = 0.0;
    for (int i = 0; i < 1000; i++) {
        double d = 0.0015 * std::sin(2 * M_PI * 10 * i * 0.001);
        res = m.update({d, d});
        if (i >= 99) {
            peak_raw_x = std::max(peak_raw_x, res.raw.x);
            peak_target_x = std::max(peak_target_x, res.target.x);
            peak_target_y = std::max(peak_target_y, res.target.y);
        } 
    }
    CHECK_NEAR(peak_raw_x - 0.37, 0.0005, kTol);
    CHECK(peak_target_x - res.target.x < 1e-9);
    CHECK(peak_target_y - res.target.y < 1e-9);
}


// Every column must sit under its own name, or the plots would silently show the wrong signal.
static void test_csv_writer() {
    const auto dir = std::filesystem::temp_directory_path() / "teleop_sim_csv_test";
    std::filesystem::remove_all(dir);
    const auto path = dir / "run.csv";         // the writer has to create the folder

    const LogRecord r{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 3, 255};
    {
        CsvWriter csv(path);
        CHECK(csv.is_open());
        csv.write(r);
        CHECK(csv.close());
        CHECK(!csv.is_open());
    }

    std::ifstream in(path);
    std::string header, row, extra;
    CHECK(static_cast<bool>(std::getline(in, header)));
    CHECK(static_cast<bool>(std::getline(in, row)));
    CHECK(!std::getline(in, extra));

    std::map<std::string, double> cells;
    std::istringstream names(header), values(row);
    std::string name, value;
    while (std::getline(names, name, ',') && std::getline(values, value, ',')) {
        cells[name] = std::stod(value);
    }
    const std::map<std::string, double> want = {
        {"tick", r.tick}, {"hand_x", r.hand_x}, {"hand_y", r.hand_y}, {"raw_x", r.raw_x},
        {"raw_y", r.raw_y}, {"target_x", r.target_x}, {"target_y", r.target_y},
        {"tip_x", r.tip_x}, {"tip_y", r.tip_y}, {"q1", r.q1}, {"q2", r.q2},
        {"q1_cmd", r.q1_cmd}, {"q2_cmd", r.q2_cmd}, {"tau1", r.tau1}, {"tau2", r.tau2},
        {"lateness_us", r.lateness_us}, {"prev_step_us", r.prev_step_us},
        {"state", r.state}, {"fault_flags", r.fault_flags}};
    CHECK(cells == want);

    std::filesystem::remove_all(dir);
}

int main() {
    RUN(test_near_rejects_nan);

    RUN(test_round_trip);
    RUN(test_continuity);
    RUN(test_jacobian);
    RUN(test_guard);

    RUN(test_pid_step_response);
    RUN(test_pid_anti_windup);
    RUN(test_pid_windup_without_guard);
    RUN(test_pid_bad_measured);
    RUN(test_pid_bad_target);
    RUN(test_pid_bad_dt);
    RUN(test_pid_first_call_bad);
    RUN(test_pid_nan_gap_derivative);
    RUN(test_pid_d_filter);
    RUN(test_pid_reset);
    RUN(test_pid_feedforward);
    RUN(test_pid_stall_time);

    RUN(test_filter_moving_average);
    RUN(test_filter_cancel_tremor);
    RUN(test_filter_cancel_tremor2);
    RUN(test_ramp);
    RUN(test_filter_reset);
    RUN(test_filter_ema_10hz);
    RUN(test_filter_first_sample);

    RUN(test_spsc_pop_from_empty);
    RUN(test_spsc_full);
    RUN(test_spsc_fifo);
    RUN(test_spsc_wraparound);
    RUN(test_spsc_threads);

    RUN(test_periodic_loop_normal_run);
    RUN(test_periodic_loop_stall);
    RUN(test_periodic_loop_stop);
    RUN(test_periodic_loop_bad_config);

    RUN(test_simarm_under_load);
    RUN(test_simarm_brake);
    RUN(test_simarm_brake_release);
    RUN(test_simarm_equal);
    RUN(test_simarm_joints_independent);

    RUN(test_handsim_seed);
    RUN(test_handsim_latest);
    RUN(test_handsim_circle);
    RUN(test_handsim_same_point);
    RUN(test_handsim_compare);

    RUN(test_mapper_no_jump);
    RUN(test_mapper_scale);
    RUN(test_mapper_reengage);
    RUN(test_mapper_bad_hand);
    RUN(test_mapper_bad_engage);
    RUN(test_mapper_tremor);

    // RUN(test_csv_writer);

    const int failed = check::failures;
    std::printf("%d failed check(s)\n", failed);
    return failed == 0 ? 0 : 1;
}
