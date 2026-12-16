#pragma once

#include <atomic>
#include <cmath>
#include <cstdio>

// Always-on checks: unlike assert, these still run when NDEBUG is defined.
// A failed check prints its location and the test carries on.
namespace check {

inline std::atomic<int> failures{0};       // atomic: two-thread tests may check from both threads

// Written so that a NaN on either side is never "near".
inline bool near(double a, double b, double tol) { return std::fabs(a - b) <= tol; }

inline void that(bool ok, const char* expr, const char* file, int line) {
    if (ok) return;
    ++failures;
    std::printf("%s:%d: CHECK(%s) failed\n", file, line, expr);
}

inline void that_near(double a, double b, double tol,
                      const char* expr, const char* file, int line) {
    if (near(a, b, tol)) return;
    ++failures;
    std::printf("%s:%d: CHECK_NEAR(%s) failed: %.12g vs %.12g, tolerance %g\n",
                file, line, expr, a, b, tol);
}

inline void run(const char* name, void (*test)()) {
    const int before = failures;
    test();
    std::printf("%s %s\n", failures == before ? "PASS" : "FAIL", name);
}

}  // namespace check

#define CHECK(cond) check::that(static_cast<bool>(cond), #cond, __FILE__, __LINE__)
#define CHECK_NEAR(a, b, tol) \
    check::that_near((a), (b), (tol), #a ", " #b, __FILE__, __LINE__)
#define RUN(test) check::run(#test, test)
