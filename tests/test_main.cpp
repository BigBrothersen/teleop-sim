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
#include "pipeline.hpp"
#include "safety.hpp"
#include "faults.hpp"
#include "logger.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <new>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();

static std::mt19937 gen(42);   // fixed seed, so a failure can be reproduced

// ---------------------------------------------------------------- allocation counter

// Replaces operator new for the whole test program. It counts only while a thread turns it on,
// so other threads and the test's own setup do not show up.
static thread_local bool counting = false;
static thread_local long allocations = 0;

[[gnu::noinline]] void* operator new(std::size_t size) {
    if (counting) allocations++;
    if (void* p = std::malloc(size == 0 ? 1 : size)) return p;
    throw std::bad_alloc();
}
[[gnu::noinline]] void operator delete(void* p) noexcept { std::free(p); }
[[gnu::noinline]] void operator delete(void* p, std::size_t) noexcept { std::free(p); }

template <class F>
static long count_allocations(F work) {
    allocations = 0;
    counting = true;
    work();
    counting = false;
    return allocations;
}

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


// ---- Pipeline ----

// Fakes: the test sets what the sensor and the hand report, and sees what the pipeline did.
struct FakeArm : ArmIO {
    Joints q{};
    bool valid = true, brakes = false;
    std::array<double, 2> torque{};
    double time = 0.0;
    bool read(Joints& measured) override { measured = q; return valid; }
    void write(const std::array<double, 2>& torque_nm) override { torque = torque_nm; }
    void set_brakes(bool on) override { brakes = on; }
    void step(double seconds) override { time += seconds; }
};

struct FakeHand : HandSource {
    Point pos{};
    bool pedal = true, fresh = true;
    double time = 0.0;
    bool latest(Point& hand, bool& engaged) override {
        if (!fresh) return false;
        hand = pos;
        engaged = pedal;
        return true;
    }
    void step(double seconds) override { time += seconds; }
};

static Joints start_pose() { return *TwoLinkArm(0.30, 0.25).ik({0.37, 0.20}, {0.0, 1.0}); }

static SimArmIO sim_arm(double load) {
    const Joints q = start_pose();
    Joint j1{0.01, 0.05, load}, j2{0.01, 0.05, load};
    j1.theta = q.q1;
    j2.theta = q.q2;
    return SimArmIO({j1, j2}, {1.0, 1.0}, false);
}

static CycleInfo cycle(std::uint64_t tick, std::uint64_t elapsed = 1) { return {tick, elapsed, 0.0, 0.0}; }

static bool in_state(const LogRecord& r, State s) { return r.state == static_cast<std::uint8_t>(s); }

static double biggest_move(const LogRecord& a, const LogRecord& b) {
    return std::max(std::abs(a.q1_cmd - b.q1_cmd), std::abs(a.q2_cmd - b.q2_cmd));
}

// The whole 10 s nominal run. Error limits are the ones in the brief: 2 mm and 0.3 mm.
static void test_pipeline_nominal() {
    SimArmIO arm = sim_arm(1.0);
    SurgeonHand hand{HandConfig{}};
    hand.set_engaged(true);
    Pipeline pipe(arm, hand, start_pose());

    double sum_path = 0.0, sum_target = 0.0, peak_torque = 0.0;
    int n = 0, not_following = 0;
    for (std::uint64_t k = 0; k < 10000; k++) {
        const LogRecord r = pipe.step(cycle(k));
        if (!in_state(r, State::Following)) not_following++;
        peak_torque = std::max({peak_torque, std::abs(r.tau1), std::abs(r.tau2)});
        if (k < 1000) continue;                 // let the filter and the PID settle
        const Point path = Point{0.35, 0.20} + hand.intended() / 3.0;
        sum_path += std::pow(r.tip_x - path.x, 2) + std::pow(r.tip_y - path.y, 2);
        sum_target += std::pow(r.tip_x - r.target_x, 2) + std::pow(r.tip_y - r.target_y, 2);
        n++;
    }
    CHECK(not_following == 0);
    CHECK(peak_torque <= 3.0);
    CHECK(std::sqrt(sum_path / n) < 0.002);
    CHECK(std::sqrt(sum_target / n) < 0.0003);
}

// With no error the torque is the feedforward alone; a small step then shows P, I and filtered D.
static void test_pipeline_pid_settings() {
    FakeArm arm;
    arm.q = start_pose();
    FakeHand hand;
    hand.pedal = false;
    Pipeline pipe(arm, hand, arm.q);
    pipe.step(cycle(0));
    CHECK_NEAR(arm.torque[0], 1.0, kTol);
    CHECK_NEAR(arm.torque[1], 1.0, kTol);

    arm.q.q1 += 0.001;
    pipe.step(cycle(1));
    // ff 1.0, P 20 * 0.001, I 200 * 0.001 * 0.001, D 0.6 * 0.1 * (0.001 rad / 0.001 s)
    CHECK_NEAR(arm.torque[0], 1.0 - 0.02 - 0.0002 - 0.06, kTol);
    CHECK_NEAR(arm.torque[1], 1.0, kTol);
}

// The load is 10% more than the feedforward expects, so only a fixed command keeps the arm in place.
static void test_pipeline_ready_holds() {
    SimArmIO arm = sim_arm(1.1);
    FakeHand hand;
    hand.pedal = false;
    const Joints start = start_pose();
    Pipeline pipe(arm, hand, start);
    LogRecord r{};
    for (std::uint64_t k = 0; k < 5000; k++) r = pipe.step(cycle(k));
    CHECK(in_state(r, State::Ready));
    CHECK_NEAR(r.q1_cmd, start.q1, kTol);
    CHECK_NEAR(r.q2_cmd, start.q2, kTol);
    CHECK_NEAR(r.q1, start.q1, 1e-6);
    CHECK_NEAR(r.q2, start.q2, 1e-6);
}

// Release the pedal at 4 s and press it again at 5 s, while the hand keeps moving.
static void test_pipeline_clutch() {
    SimArmIO arm = sim_arm(1.0);
    SurgeonHand hand{HandConfig{}};
    Pipeline pipe(arm, hand, start_pose());
    LogRecord prev{};
    double jump = 0.0;
    int wrong_state = 0;
    for (std::uint64_t k = 0; k < 6000; k++) {
        const bool pedal = k < 4000 || k >= 5000;
        hand.set_engaged(pedal);
        const LogRecord r = pipe.step(cycle(k));
        if (!in_state(r, pedal ? State::Following : State::Ready)) wrong_state++;
        if (k > 0) jump = std::max(jump, biggest_move(r, prev));
        if (k == 5000) {                        // pressed again: the target starts at the tip
            CHECK_NEAR(r.target_x, r.tip_x, kTol);
            CHECK_NEAR(r.target_y, r.tip_y, kTol);
        }
        prev = r;
    }
    CHECK(wrong_state == 0);
    CHECK(jump < 0.001);                        // rad per cycle; the speed limit alone allows 0.003
}

// The hand moves 0.9 m, so the target leaves the arm's reach, and then comes back.
static void test_pipeline_unreachable() {
    SimArmIO arm = sim_arm(1.0);
    FakeHand hand;
    const Joints start = start_pose();
    Pipeline pipe(arm, hand, start);
    LogRecord prev = pipe.step(cycle(0));
    LogRecord r = prev;
    int holding = 0, moved_while_holding = 0;
    double jump = 0.0;
    for (std::uint64_t k = 1; k < 4000; k++) {
        hand.pos.x = (k >= 1000 && k < 2000) ? 0.9 : 0.0;
        r = pipe.step(cycle(k));
        const double move = biggest_move(r, prev);
        jump = std::max(jump, move);
        if (in_state(r, State::Holding)) {
            holding++;
            if (move != 0.0) moved_while_holding++;
        }
        if (k == 1999) CHECK(in_state(r, State::Holding));
        prev = r;
    }
    CHECK(holding > 900);
    CHECK(moved_while_holding == 0);
    CHECK(jump <= 0.003 + kTol);                // 3 rad/s for 1 ms
    CHECK(in_state(r, State::Following));
    CHECK_NEAR(r.q1, start.q1, 1e-4);
    CHECK_NEAR(r.q2, start.q2, 1e-4);
}

// After a stall, the arm, the hand and the speed limit must all use the real elapsed time.
static void test_pipeline_elapsed_time() {
    FakeArm arm;
    arm.q = start_pose();
    FakeHand hand;
    const Joints start{arm.q.q1 + 0.5, arm.q.q2 - 0.5};     // far away, so the speed limit is active
    Pipeline pipe(arm, hand, start);
    LogRecord r = pipe.step(cycle(0));
    CHECK_NEAR(r.q1_cmd, start.q1 - 0.003, kTol);
    CHECK_NEAR(r.q2_cmd, start.q2 + 0.003, kTol);
    r = pipe.step(cycle(2, 2));
    CHECK_NEAR(r.q1_cmd, start.q1 - 0.009, kTol);
    CHECK_NEAR(r.q2_cmd, start.q2 + 0.009, kTol);
    CHECK_NEAR(arm.time, 0.003, kTol);
    CHECK_NEAR(hand.time, 0.003, kTol);
}

// The target at 0.12 m needs joint 2 at about 155 degrees, past its 150 degree limit.
static void test_pipeline_joint_limit() {
    FakeArm arm;
    arm.q = {0.0, radians(149.0)};
    FakeHand hand;
    Pipeline pipe(arm, hand, arm.q);
    LogRecord r = pipe.step(cycle(0));
    const double shrink = 0.12 / std::hypot(r.tip_x, r.tip_y) - 1.0;
    hand.pos = {3.0 * shrink * r.tip_x, 3.0 * shrink * r.tip_y};
    double peak = 0.0;
    for (std::uint64_t k = 1; k < 500; k++) {
        r = pipe.step(cycle(k));
        peak = std::max(peak, std::abs(r.q2_cmd));
    }
    CHECK_NEAR(std::hypot(r.raw_x, r.raw_y), 0.12, kTol);
    CHECK(peak <= radians(150.0) + kTol);
}

// The brief: 1-3 bad readings freeze the command (Holding), then following resumes.
static void test_pipeline_bad_reading() {
    FakeArm arm;
    arm.q = start_pose();
    FakeHand hand;
    Pipeline pipe(arm, hand, arm.q);
    LogRecord before{}, r{};
    for (std::uint64_t k = 0; k < 10; k++) before = pipe.step(cycle(k));

    arm.valid = false;
    for (std::uint64_t k = 10; k < 12; k++) {
        r = pipe.step(cycle(k));
        CHECK(in_state(r, State::Holding));
        CHECK(biggest_move(r, before) == 0.0);
        CHECK_NEAR(arm.torque[0], before.tau1, kTol);       // zero torque would drop the arm
        CHECK_NEAR(arm.torque[1], before.tau2, kTol);
    }
    arm.valid = true;
    r = pipe.step(cycle(12));
    CHECK(in_state(r, State::Following));
}

// Pedal pressed while the sensor is bad: stay in Ready, then engage by itself on the first good reading.
static void test_pipeline_engage_refused() {
    FakeArm arm;
    arm.q = start_pose();
    arm.valid = false;
    FakeHand hand;
    hand.pos = {0.06, 0.03};
    Pipeline pipe(arm, hand, arm.q);
    LogRecord r = pipe.step(cycle(0));
    CHECK(in_state(r, State::Ready));
    arm.valid = true;
    r = pipe.step(cycle(1));
    CHECK(in_state(r, State::Following));
    CHECK_NEAR(r.target_x, r.tip_x, kTol);
    CHECK_NEAR(r.target_y, r.tip_y, kTol);
}

// latest() returning false means "no fresh data", not "pedal released".
static void test_pipeline_no_fresh_hand() {
    FakeArm arm;
    arm.q = start_pose();
    FakeHand hand;
    Pipeline pipe(arm, hand, arm.q);
    LogRecord before{};
    for (std::uint64_t k = 0; k < 200; k++) {
        if (k == 1) hand.pos = {0.03, 0.0};
        before = pipe.step(cycle(k));
    }
    hand.fresh = false;
    const LogRecord r = pipe.step(cycle(200));
    CHECK(in_state(r, State::Following));
    CHECK_NEAR(r.target_x, before.target_x, map_tol);
    CHECK_NEAR(r.target_y, before.target_y, map_tol);
}

static void test_pipeline_log() {
    FakeArm arm;
    arm.q = start_pose();
    FakeHand hand;
    hand.pos = {0.06, 0.03};
    Pipeline pipe(arm, hand, arm.q);
    const LogRecord r = pipe.step({7, 1, 12.5, 34.5});
    CHECK(r.tick == 7);
    CHECK(r.lateness_us == 12.5);
    CHECK(r.prev_step_us == 34.5);
    CHECK(r.hand_x == 0.06);
    CHECK(r.hand_y == 0.03);
    CHECK_NEAR(r.tip_x, 0.37, kTol);
    CHECK_NEAR(r.tip_y, 0.20, kTol);
    CHECK(r.q1 == arm.q.q1);
    CHECK(r.q2 == arm.q.q2);
    CHECK(r.tau1 == arm.torque[0]);
    CHECK(r.tau2 == arm.torque[1]);
}

// read() returns true, but joint 2 is NaN for 2 cycles: freeze, then carry on.
static void test_pipeline_nan_short() {
    FakeArm arm;
    arm.q = start_pose();
    FakeHand hand;
    Pipeline pipe(arm, hand, arm.q);
    LogRecord before{}, r{};
    std::uint64_t k = 0;
    for (; k < 10; k++) before = pipe.step(cycle(k));

    const double good = arm.q.q2;
    arm.q.q2 = kNan;
    for (int i = 0; i < 2; i++) {
        r = pipe.step(cycle(k++));
        CHECK(in_state(r, State::Holding));
        CHECK(r.fault_flags == ERR_BAD_SENSOR_READING);
        CHECK(biggest_move(r, before) == 0.0);
        CHECK(arm.torque[0] == before.tau1);
        CHECK(arm.torque[1] == before.tau2);
    }
    arm.q.q2 = good;
    r = pipe.step(cycle(k));
    CHECK(in_state(r, State::Following));
    CHECK(r.fault_flags == ERR_NONE);
}

// NaN for 10 cycles: Safehold with the brakes on from the 4th, and still so after the sensor recovers.
static void test_pipeline_nan_long() {
    FakeArm arm;
    arm.q = start_pose();
    FakeHand hand;
    Pipeline pipe(arm, hand, arm.q);
    LogRecord r{};
    std::uint64_t k = 0;
    for (; k < 10; k++) pipe.step(cycle(k));

    const double good = arm.q.q2;
    arm.q.q2 = kNan;
    for (int bad = 1; bad <= 10; bad++) {
        r = pipe.step(cycle(k++));
        CHECK(in_state(r, bad <= 3 ? State::Holding : State::Safehold));
        CHECK(arm.brakes == (bad > 3));
        CHECK(std::isfinite(r.tau1) && std::isfinite(r.tau2));
    }
    arm.q.q2 = good;
    r = pipe.step(cycle(k));
    CHECK(in_state(r, State::Safehold));
    CHECK(arm.brakes);
}

// 9 missed cycles while the arm is moving. The D filter is off, because it would hide the torque
// spike: a PID that used a fixed 1 ms here would change joint 2's torque by 0.8 N m.
static void test_pipeline_stall() {
    SimArmIO arm = sim_arm(1.0);
    SurgeonHand hand{HandConfig{}};
    hand.set_engaged(true);
    PipelineConfig cfg;
    cfg.pid.d_alpha = 1.0;
    Pipeline pipe(arm, hand, start_pose(), cfg);
    LogRecord before{};
    for (std::uint64_t k = 0; k <= 5000; k++) before = pipe.step(cycle(k));

    const LogRecord r = pipe.step(cycle(5010, 10));
    CHECK(in_state(r, State::Safehold));
    CHECK(r.fault_flags == ERR_MISSED_CYCLES);
    CHECK_NEAR(r.tau1, before.tau1, 0.2);
    CHECK_NEAR(r.tau2, before.tau2, 0.2);
}

// The arm moved 0.1 rad while the sensor was dead: after the reset it must hold where it is now.
static void test_pipeline_reset() {
    FakeArm arm;
    arm.q = start_pose();
    FakeHand hand;
    Pipeline pipe(arm, hand, arm.q);
    std::uint64_t k = 0;
    for (; k < 10; k++) pipe.step(cycle(k));

    arm.valid = false;
    for (int i = 0; i < 4; i++) pipe.step(cycle(k++));
    CHECK(!pipe.reset());                       // the sensor is still dead

    arm.valid = true;
    arm.q.q1 += 0.1;
    pipe.step(cycle(k++));
    CHECK(!pipe.reset());                       // the pedal is still pressed

    hand.pedal = false;
    pipe.step(cycle(k++));
    CHECK(arm.brakes);
    CHECK(pipe.reset());
    const LogRecord r = pipe.step(cycle(k));
    CHECK(in_state(r, State::Ready));
    CHECK(!arm.brakes);
    CHECK_NEAR(r.q1_cmd, arm.q.q1, kTol);
    CHECK_NEAR(r.q2_cmd, arm.q.q2, kTol);
    CHECK_NEAR(r.tau1, 1.0, kTol);              // the feedforward alone: no error, no old integral
    CHECK_NEAR(r.tau2, 1.0, kTol);
}

// The arm can reach (0.505, 0.10), but the box forbids it: only the workspace check can refuse this.
static void test_pipeline_outside_box() {
    FakeArm arm;
    arm.q = start_pose();
    FakeHand hand;
    Pipeline pipe(arm, hand, arm.q);
    LogRecord r = pipe.step(cycle(0));
    hand.pos = {0.405, -0.30};                  // 3 x the tip movement from (0.37, 0.20)
    for (std::uint64_t k = 1; k <= 200; k++) r = pipe.step(cycle(k));
    CHECK_NEAR(r.target_x, 0.505, kTol);
    CHECK_NEAR(r.target_y, 0.10, kTol);
    CHECK(TwoLinkArm(0.30, 0.25).ik({r.target_x, r.target_y}, arm.q).has_value());
    CHECK(in_state(r, State::Holding));
    CHECK(r.fault_flags == ERR_TARGET_UNREACHABLE);
}

// Everything the control thread does, in every state: Following, Holding, SafeHold and a reset.
// The last part runs on the real loop, whose own code must not allocate either.
static void test_control_thread_never_allocates() {
    CHECK(count_allocations([] { ::operator delete(::operator new(8)); }) == 1);    // the counter works

    auto queue = std::make_unique<SpscQueue<LogRecord, 1024>>();
    for (const bool nan : {false, true}) {
        SimArmIO sim = sim_arm(1.0);
        FaultyArmIO nan_arm(sim);
        SurgeonHand surgeon{HandConfig{}};
        surgeon.set_engaged(true);
        FaultyHand drifting(surgeon);
        ArmIO& arm = nan ? static_cast<ArmIO&>(nan_arm) : sim;
        HandSource& hand = nan ? static_cast<HandSource&>(surgeon) : drifting;
        Pipeline pipe(arm, hand, start_pose());

        bool reset_done = false, seen[4] = {};
        CHECK(count_allocations([&] {
            for (std::uint64_t tick = 0; tick < 10000; tick++) {
                if (tick == 9000) surgeon.set_engaged(false);
                if (tick == 9500) reset_done = pipe.reset();
                const LogRecord r = pipe.step(cycle(tick));
                seen[r.state] = true;
                queue->try_push(r);             // full after 1,024 records: dropping must not allocate
            }
        }) == 0);
        CHECK(reset_done == nan);
        CHECK(seen[0] && seen[1] && seen[2] && seen[3] == nan);
    }
    CHECK(queue->get_dropped() == 20000 - 1024);

    SimArmIO arm = sim_arm(1.0);
    SurgeonHand hand{HandConfig{}};
    hand.set_engaged(true);
    Pipeline pipe(arm, hand, start_pose());
    PeriodicLoop loop(std::chrono::microseconds(1000), 200,
        [&](const CycleInfo& c) { queue->try_push(pipe.step(c)); });
    CHECK(count_allocations([&] { loop.run(); }) == 0);
    CHECK(loop.get_executed() == 200);
}

Workspace ws_base(0.3, 0.25, radians(150));

struct Point_Valid {
    Point point;
    bool valid;
};

#include <iostream>

static void test_workspace() {
    Workspace ws = ws_base;
    std::vector<Point_Valid> test_cases = {
        // The demo circle: start point, left, top, bottom
        {Point{0.37, 0.20}, true},
        {Point{0.33, 0.20}, true},
        {Point{0.35, 0.22}, true},
        {Point{0.35, 0.18}, true},

        // Each side of the box: on the edge, then 1 mm outside
        {Point{0.10, 0.30}, true},
        {Point{0.099, 0.30}, false},
        {Point{0.50, 0.0}, true},
        {Point{0.501, 0.0}, false},
        {Point{0.20, 0.45}, true},
        {Point{0.20, 0.451}, false},
        {Point{0.30, -0.30}, true},
        {Point{0.30, -0.301}, false},

        // Each side of the ring, inside the box: the limits are r = 0.1703 and r = 0.53
        {Point{0.1368, 0.1026}, true},         // r = 0.171
        {Point{0.1352, 0.1014}, false},        // r = 0.169
        {Point{0.4232, 0.3174}, true},         // r = 0.529
        {Point{0.4248, 0.3186}, false},        // r = 0.531

        // Full extension (r = 0.55): the arm can reach these, but the margin refuses them
        {Point{0.55, 0.0}, false},
        {Point{0.0, 0.55}, false},
        {Point{-0.55, 0.0}, false},
        {Point{0.0, -0.55}, false},

        // Outside r_max (> 0.55)
        {Point{0.5501, 0.0}, false},
        {Point{0.0, 0.5501}, false},
        {Point{-0.5501, 0.0}, false},
        {Point{0.0, -0.5501}, false},

        // Dead zone / inner radius (r_min ≈ 0.1503238)
        {Point{0.0, 0.0}, false},              // Origin
        {Point{0.10, 0.0}, false},             // Inside r_min
        {Point{0.1503238, 0.0}, false},        // Right at r_min (|q2| = 150 deg)

        // Reachable, but behind the box
        {Point{-0.20, 0.0}, false},            // Both elbow positions work
        {Point{-0.35, 0.25}, false},           // Only one elbow position works

        // Invalid floating-point values
        {Point{kNan, 0.0}, false},
        {Point{0.0, kNan}, false},
        {Point{kNan, kNan}, false},
        {Point{kInf, 0.0}, false},
        {Point{0.0, kInf}, false},
        {Point{-0.0, 0.0}, false},             // Signed zero at origin (still r = 0)
    };

    for (const auto &it : test_cases) {
        bool check = ws.point_allowed(it.point) == it.valid;
        CHECK(check);
        if (!check) std::cout << it.point.x << " " << it.point.y << " " << it.valid << std::endl;
    }
}

static void test_safety_monitor_start() {
    SafetyMonitor monitor;
    CHECK(monitor.state() == State::Ready);
    monitor.target_result(true);
    CHECK(monitor.state() == State::Ready);
    CHECK(monitor.flags() == ERR_NONE);
    CHECK(monitor.brakes_needed() == false);
}

static void test_safety_monitor_pedal() {
    SafetyMonitor monitor;
    monitor.engaged();
    CHECK(monitor.state() == State::Following);
    monitor.pedal_released();
    CHECK(monitor.state() == State::Ready);
}

static void test_safety_monitor_target() {
    SafetyMonitor monitor;
    monitor.engaged();
    monitor.target_result(false);
    CHECK(monitor.state() == State::Holding);
    CHECK(monitor.flags() == ERR_TARGET_UNREACHABLE);
    monitor.check_cycle(true, 1, {0.1, 1.0});
    CHECK(monitor.flags() == ERR_NONE);
    monitor.target_result(true);
    CHECK(monitor.state() == State::Following);
}

static const Joints pose{0.1, 1.0};             // any valid reading, far from the limits

// A monitor that has had one good cycle and is Following.
static SafetyMonitor following() {
    SafetyMonitor monitor;
    monitor.check_cycle(true, 1, pose);
    monitor.engaged();
    return monitor;
}

// Up to 3 bad readings in a row only freeze the arm, and one good reading starts the count again.
static void test_safety_monitor_three_bad() {
    SafetyMonitor monitor = following();
    for (int i = 0; i < 3; i++) {
        monitor.check_cycle(false, 1, pose);
        monitor.target_result(false);
        CHECK(monitor.state() == State::Holding);
        CHECK(monitor.flags() == ERR_BAD_SENSOR_READING);
        CHECK(!monitor.brakes_needed());
    }
    monitor.check_cycle(true, 1, pose);
    monitor.target_result(true);
    CHECK(monitor.state() == State::Following);
    monitor.check_cycle(false, 1, pose);
    CHECK(monitor.state() != State::Safehold);
}

// The 4th bad reading is a dead sensor. A good reading afterwards must not resume by itself.
static void test_safety_monitor_four_bad() {
    SafetyMonitor monitor = following();
    for (int i = 0; i < 4; i++) monitor.check_cycle(false, 1, pose);
    CHECK(monitor.state() == State::Safehold);
    CHECK(monitor.brakes_needed());
    monitor.check_cycle(true, 1, pose);
    CHECK(monitor.state() == State::Safehold);
    CHECK(monitor.brakes_needed());
}

static void test_safety_monitor_dead_in_ready() {
    SafetyMonitor monitor;
    for (int i = 0; i < 4; i++) monitor.check_cycle(false, 1, pose);
    CHECK(monitor.state() == State::Safehold);
    CHECK(monitor.brakes_needed());
}

// 3 elapsed ticks are 2 missed cycles, which is tolerated; 4 are 3 missed cycles.
static void test_safety_monitor_missed_cycles() {
    SafetyMonitor monitor = following();
    monitor.check_cycle(true, 3, pose);
    CHECK(monitor.state() == State::Following);
    monitor.check_cycle(true, 4, pose);
    CHECK(monitor.state() == State::Safehold);
    CHECK(monitor.flags() == ERR_MISSED_CYCLES);
    CHECK(!monitor.brakes_needed());            // the sensor works, so the PID can hold the arm
}

static void test_safety_monitor_joint_limit() {
    const double inside = radians(149), outside = radians(151);
    SafetyMonitor allowed = following();
    allowed.check_cycle(true, 1, {inside, -inside});
    CHECK(allowed.state() == State::Following);

    const std::vector<Joints> beyond = {{outside, 0}, {-outside, 0}, {0, outside}, {0, -outside}};
    for (const Joints &q : beyond) {
        SafetyMonitor monitor = following();
        monitor.check_cycle(true, 1, q);
        CHECK(monitor.state() == State::Safehold);
        CHECK(monitor.flags() == ERR_JOINT_LIMIT_EXCEEDED);
        CHECK(!monitor.reset(false));
    }
}

// Only a manual reset leaves Safehold, so none of these calls may.
static void test_safety_monitor_safehold_stays() {
    SafetyMonitor monitor = following();
    monitor.check_cycle(true, 4, pose);
    monitor.pedal_released();
    CHECK(monitor.state() == State::Safehold);
    monitor.engaged();
    CHECK(monitor.state() == State::Safehold);
    monitor.target_result(true);
    CHECK(monitor.state() == State::Safehold);
    monitor.target_result(false);
    CHECK(monitor.state() == State::Safehold);
}

// Safehold starts with a working sensor, which then dies: the brakes must still come on.
static void test_safety_monitor_late_brakes() {
    SafetyMonitor monitor = following();
    monitor.check_cycle(true, 4, pose);
    for (int i = 0; i < 3; i++) monitor.check_cycle(false, 1, pose);
    CHECK(!monitor.brakes_needed());
    monitor.check_cycle(false, 1, pose);
    CHECK(monitor.brakes_needed());
}

static void test_safety_monitor_reset() {
    SafetyMonitor monitor = following();
    CHECK(!monitor.reset(false));               // not in Safehold
    CHECK(monitor.state() == State::Following);

    for (int i = 0; i < 4; i++) monitor.check_cycle(false, 1, pose);
    CHECK(!monitor.reset(false));               // the sensor is still dead
    monitor.check_cycle(true, 1, pose);
    CHECK(!monitor.reset(true));                // the pedal is pressed
    CHECK(monitor.state() == State::Safehold);
    CHECK(monitor.brakes_needed());

    CHECK(monitor.reset(false));
    CHECK(monitor.state() == State::Ready);
    CHECK(!monitor.brakes_needed());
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

// ---------------------------------------------------------------- faults

// Compared with a plain arm that gets the same commands, only joint 2 on the 12 bad ticks may differ.
// The loop misses 9 ticks after tick 5000, so the wrapper must count time and not calls.
static void test_faulty_arm() {
    SimArmIO plain = sim_arm(1.0), wrapped = sim_arm(1.0);
    FaultyArmIO faulty(wrapped);

    int bad_ticks = 0;
    std::uint64_t elapsed = 1;
    for (std::uint64_t tick = 0; tick < 10000; tick += elapsed) {
        for (ArmIO* arm : {static_cast<ArmIO*>(&plain), static_cast<ArmIO*>(&faulty)}) {
            arm->write({1.01, 0.99});
            arm->set_brakes(tick >= 8000);
            arm->step(static_cast<double>(elapsed) * dt);
        }
        Joints want{}, got{};
        CHECK(plain.read(want));
        CHECK(faulty.read(got));                // the sensor claims to be fine, even when it is not
        const bool bad = (tick >= 3000 && tick <= 3001) || (tick >= 6000 && tick <= 6009);
        CHECK(got.q1 == want.q1);
        CHECK(bad ? std::isnan(got.q2) : got.q2 == want.q2);
        if (std::isnan(got.q2)) bad_ticks++;
        elapsed = 1 + missed_after(tick);
    }
    CHECK(bad_ticks == 12);
}

// A sensor that already reports a failure must not look healthy through the wrapper.
static void test_faulty_arm_keeps_failure() {
    FakeArm arm;
    arm.valid = false;
    FaultyArmIO faulty(arm);
    faulty.step(dt);
    Joints q{};
    CHECK(!faulty.read(q));
}

// The drift is added to x only: 0 at 3 s, 0.75 m at 5 s, 0 again at 7 s, and never a jump.
static void test_faulty_hand() {
    SurgeonHand plain{HandConfig{}}, wrapped{HandConfig{}};
    FaultyHand faulty(wrapped);
    double before = 0.0, peak = 0.0, peak_time = 0.0, biggest_jump = 0.0;
    for (int k = 1; k <= 10000; k++) {
        plain.step(dt);
        faulty.step(dt);
        wrapped.set_engaged(k % 2 == 0);
        Point want{}, got{};
        bool engaged = false, ignored = false;
        CHECK(plain.latest(want, ignored));
        CHECK(faulty.latest(got, engaged));
        CHECK(engaged == (k % 2 == 0));
        CHECK(got.y == want.y);
        const double drift = got.x - want.x;
        if (k < 3000 || k > 7000) CHECK(drift == 0.0);
        biggest_jump = std::max(biggest_jump, std::abs(drift - before));
        if (drift > peak) { peak = drift; peak_time = k * dt; }
        before = drift;
    }
    CHECK_NEAR(peak, 0.75, 1e-6);
    CHECK_NEAR(peak_time, 5.0, 0.002);
    CHECK(biggest_jump < 0.001);                // m per tick
}

// ---------------------------------------------------------------- fault scenarios

// Runs 10 s like run_scenario() in main.cpp and returns one record per cycle.
static std::vector<LogRecord> run_10s(ArmIO& arm, HandSource& hand, bool stall = false) {
    Pipeline pipe(arm, hand, start_pose());
    std::vector<LogRecord> log;
    std::uint64_t elapsed = 1;
    for (std::uint64_t tick = 0; tick < 10000; tick += elapsed) {
        log.push_back(pipe.step(cycle(tick, elapsed)));
        elapsed = 1 + (stall ? missed_after(tick) : 0);
    }
    return log;
}

// The tick and the new state, for every record whose state differs from the one before.
static std::vector<std::pair<std::uint64_t, State>> state_changes(const std::vector<LogRecord>& log) {
    std::vector<std::pair<std::uint64_t, State>> changes;
    for (std::size_t i = 0; i < log.size(); i++) {
        if (i == 0 || log[i].state != log[i - 1].state) {
            changes.push_back({log[i].tick, static_cast<State>(log[i].state)});
        }
    }
    return changes;
}

// The target leaves the workspace at about 4 s: hold still, then catch up at no more than 3 rad/s.
static void test_scenario_unreachable() {
    SimArmIO arm = sim_arm(1.0);
    SurgeonHand surgeon{HandConfig{}};
    surgeon.set_engaged(true);
    FaultyHand hand(surgeon);
    const std::vector<LogRecord> log = run_10s(arm, hand);

    const auto changes = state_changes(log);
    CHECK(changes.size() == 3);
    if (changes.size() != 3) return;
    CHECK(changes[0].second == State::Following);
    CHECK(changes[1].second == State::Holding);
    CHECK(changes[2].second == State::Following);
    CHECK(changes[1].first >= 3900 && changes[1].first <= 4200);
    CHECK(changes[2].first > 5000 && changes[2].first < 7000);

    for (std::size_t i = 1; i < log.size(); i++) {
        const bool holding = in_state(log[i], State::Holding);
        CHECK(log[i].fault_flags == (holding ? ERR_TARGET_UNREACHABLE : ERR_NONE));
        CHECK(biggest_move(log[i], log[i - 1]) <= (holding ? 0.0 : 3.0 * dt + kTol));
    }
    const LogRecord& last = log.back();         // caught up again
    CHECK(std::hypot(last.tip_x - last.target_x, last.tip_y - last.target_y) < 0.001);
}

// 2 bad readings: hold and carry on. 10 bad readings: SafeHold with the brakes on from the 4th.
static void test_scenario_nan() {
    SimArmIO sim = sim_arm(1.0);
    FaultyArmIO arm(sim);
    SurgeonHand hand{HandConfig{}};
    hand.set_engaged(true);
    const std::vector<LogRecord> log = run_10s(arm, hand);

    const std::vector<std::pair<std::uint64_t, State>> want = {
        {0, State::Following}, {3000, State::Holding}, {3002, State::Following},
        {6000, State::Holding}, {6003, State::Safehold}};
    CHECK(state_changes(log) == want);
    CHECK(log.size() == 10000);
    for (const LogRecord& r : log) CHECK(std::isfinite(r.tau1) && std::isfinite(r.tau2));
    CHECK(log[6010].q1 == log.back().q1);       // the sensor is back, and the brakes hold the arm
    CHECK(log[6010].q2 == log.back().q2);
}

// 9 missed ticks after tick 5000: SafeHold on the next cycle, which is tick 5010, and the arm stays there.
static void test_scenario_stall() {
    SimArmIO arm = sim_arm(1.0);
    SurgeonHand hand{HandConfig{}};
    hand.set_engaged(true);
    const std::vector<LogRecord> log = run_10s(arm, hand, true);

    const std::vector<std::pair<std::uint64_t, State>> want = {
        {0, State::Following}, {5010, State::Safehold}};
    CHECK(state_changes(log) == want);
    CHECK(log.size() == 9991);
    const LogRecord& late = log[5001];          // tick 5010
    const LogRecord& last = log.back();
    CHECK(late.fault_flags == ERR_MISSED_CYCLES);   // flags describe one cycle; the state stays
    CHECK(last.q1_cmd == late.q1_cmd && last.q2_cmd == late.q2_cmd);
    CHECK_NEAR(last.q1, last.q1_cmd, 0.001);
    CHECK_NEAR(last.q2, last.q2_cmd, 0.001);
}

// ---------------------------------------------------------------- Logger

// Records are pushed with no pauses, so the queue overflows: every one must be written or counted
// as dropped, never lost silently.
static void test_logger_threads() {
    const auto dir = std::filesystem::temp_directory_path() / "teleop_sim_logger_test";
    auto queue = std::make_unique<SpscQueue<LogRecord, 1024>>();
    CsvWriter csv(dir / "threads.csv");
    CHECK(csv.is_open());
    Logger logger(*queue, csv);

    std::thread reader([&] { logger.run(); });
    std::thread producer([&] {
        for (std::uint64_t tick = 0; tick < 10000; tick++) {
            LogRecord r{};
            r.tick = tick;
            queue->try_push(r);
        }
        logger.finish();
    });
    producer.join();
    reader.join();
    CHECK(logger.written() + queue->get_dropped() == 10000);
    CHECK(csv.close());
    std::filesystem::remove_all(dir);
}

// finish() comes before run(): the records already in the queue must still reach the file.
static void test_logger_empties_queue_at_end() {
    const auto dir = std::filesystem::temp_directory_path() / "teleop_sim_logger_end_test";
    auto queue = std::make_unique<SpscQueue<LogRecord, 1024>>();
    CsvWriter csv(dir / "end.csv");
    Logger logger(*queue, csv);
    for (int i = 0; i < 100; i++) CHECK(queue->try_push(LogRecord{}));
    logger.finish();
    logger.run();
    CHECK(logger.written() == 100);
    CHECK(csv.close());

    std::ifstream in(dir / "end.csv");
    int lines = 0;
    for (std::string line; std::getline(in, line);) lines++;
    CHECK(lines == 101);                        // the header and 100 rows
    std::filesystem::remove_all(dir);
}

int main() {
    RUN(test_workspace);
    RUN(test_safety_monitor_start);
    RUN(test_safety_monitor_pedal);
    RUN(test_safety_monitor_target);
    RUN(test_safety_monitor_three_bad);
    RUN(test_safety_monitor_four_bad);
    RUN(test_safety_monitor_dead_in_ready);
    RUN(test_safety_monitor_missed_cycles);
    RUN(test_safety_monitor_joint_limit);
    RUN(test_safety_monitor_safehold_stays);
    RUN(test_safety_monitor_late_brakes);
    RUN(test_safety_monitor_reset);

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

    RUN(test_pipeline_nominal);
    RUN(test_pipeline_pid_settings);
    RUN(test_pipeline_ready_holds);
    RUN(test_pipeline_clutch);
    RUN(test_pipeline_unreachable);
    RUN(test_pipeline_elapsed_time);
    RUN(test_pipeline_joint_limit);
    RUN(test_pipeline_bad_reading);
    RUN(test_pipeline_engage_refused);
    RUN(test_pipeline_no_fresh_hand);
    RUN(test_pipeline_log);
    RUN(test_pipeline_nan_short);
    RUN(test_pipeline_nan_long);
    RUN(test_pipeline_stall);
    RUN(test_pipeline_reset);
    RUN(test_pipeline_outside_box);

    RUN(test_faulty_arm);
    RUN(test_faulty_arm_keeps_failure);
    RUN(test_faulty_hand);

    RUN(test_scenario_unreachable);
    RUN(test_scenario_nan);
    RUN(test_scenario_stall);

    RUN(test_control_thread_never_allocates);

    RUN(test_logger_threads);
    RUN(test_logger_empties_queue_at_end);

    RUN(test_csv_writer);

    const int failed = check::failures;
    std::printf("%d failed check(s)\n", failed);
    return failed == 0 ? 0 : 1;
}
