#include "check.hpp"
#include "interfaces.hpp"
#include "../include/arm_kinematics.hpp"

#include <limits>
#include <random>

// The harness itself: a NaN must never count as close to anything.
static void test_near_rejects_nan() {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    CHECK(check::near(1.0, 1.0 + 1e-10, 1e-9));
    CHECK(!check::near(1.0, 1.1, 1e-9));
    CHECK(!check::near(nan, 1.0, 1e9));
    CHECK(!check::near(1.0, nan, 1e9));
}

std::mt19937 gen(42);

Point random_reachable_point(double L1, double L2) {
    std::uniform_real_distribution<double> angle_dist(-M_PI, M_PI);

    const double theta1 = angle_dist(gen);
    const double theta2 = angle_dist(gen);

    const double x = L1 * std::cos(theta1) + L2 * std::cos(theta1 + theta2);
    const double y = L1 * std::sin(theta1) + L2 * std::sin(theta1 + theta2);

    return Point{x, y};
}


static void test_round_trip() {
    double l1 = 0.3;
    double l2 = 0.25;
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

static void test_continuity() {
    double l1 = 0.3;
    double l2 = 0.25;
    TwoLinkArm tla(l1, l2);
    int num_steps = 200;
    constexpr double step_deg = 0.1;
    constexpr double step_rad = radians(0.1);
    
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
    Joints curr{radians(170), radians(40)};

    // unreachable point
    Point unreachable{1000, 1000};
    CHECK(!tla.ik(unreachable, curr));

    unreachable = Point{0, 0};
    CHECK(!tla.ik(unreachable, curr));

    unreachable = Point{0.551, 0};
    CHECK(!tla.ik(unreachable, curr));

    // negative unreachable
    Point neg_unreachable{-1000, -1000};
    CHECK(!tla.ik(neg_unreachable, curr));

    // NaN point
    Point nan{std::numeric_limits<double>::quiet_NaN(), 1000};
    CHECK(!tla.ik(nan, curr));

    // infinite
    Point inf{std::numeric_limits<double>::infinity(), 1000};
    CHECK(!tla.ik(inf, curr));

    // NaN joint
    Point p = random_reachable_point(0.3, 0.25);
    Joints j_nan{std::numeric_limits<double>::quiet_NaN(), radians(40)};
    CHECK(!tla.ik(p, j_nan));

    // infinite joint
    Joints j_inf{std::numeric_limits<double>::infinity(), radians(40)};
    CHECK(!tla.ik(p, j_inf));

    j_inf = Joints{radians(40), std::numeric_limits<double>::infinity()};

}

static void test_jacobian() {
    double h = 1e-6;
    TwoLinkArm tla(0.3, 0.25);

    const double tol = 1e-5;

    std::uniform_real_distribution<double> angle_dist(-M_PI, M_PI);
    for (int i = 0; i < 1000; i++) {
        Joints q{angle_dist(gen), angle_dist(gen)};
        Point p0 = tla.fk(q);
        auto J = tla.jacobian(q);

        // Column 0: nudge t1
        Point p1 = tla.fk(Joints{q.q1 + h, q.q2});
        double dx_dt1 = (p1.x - p0.x) / h;
        double dy_dt1 = (p1.y - p0.y) / h;
        CHECK_NEAR(J[0][0], dx_dt1, tol);
        CHECK_NEAR(J[1][0], dy_dt1, tol);

        Point p2 = tla.fk(Joints{q.q1, q.q2 + h});
        double dx_dt2 = (p2.x - p0.x) / h;
        double dy_dt2 = (p2.y - p0.y) / h;
        CHECK_NEAR(J[0][1], dx_dt2, tol);
        CHECK_NEAR(J[1][1], dy_dt2, tol);
    }
}




int main() {
    RUN(test_near_rejects_nan);
    RUN(test_round_trip);
    RUN(test_continuity);
    RUN(test_jacobian);
    RUN(test_guard);

    const int failed = check::failures;
    std::printf("%d failed check(s)\n", failed);
    return failed == 0 ? 0 : 1;
}
