#include "check.hpp"
#include "interfaces.hpp"

#include <limits>

// The harness itself: a NaN must never count as close to anything.
static void test_near_rejects_nan() {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    CHECK(check::near(1.0, 1.0 + 1e-10, 1e-9));
    CHECK(!check::near(1.0, 1.1, 1e-9));
    CHECK(!check::near(nan, 1.0, 1e9));
    CHECK(!check::near(1.0, nan, 1e9));
}

int main() {
    RUN(test_near_rejects_nan);

    const int failed = check::failures;
    std::printf("%d failed check(s)\n", failed);
    return failed == 0 ? 0 : 1;
}
