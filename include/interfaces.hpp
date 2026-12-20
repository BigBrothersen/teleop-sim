#pragma once

#include <array>
#include <cstdint>
#include <type_traits>

struct Joints { double q1, q2; };          // rad
struct Point  { 
    double x, y;
    constexpr Point operator+(const Point &o) const {
        return {x + o.x, y + o.y};
    }
    constexpr Point operator-(const Point &o) const {
        return {x - o.x, y - o.y};
    }
    constexpr Point operator*(const double scale) const {
        return {x * scale, y * scale};
    }
    constexpr Point operator/(const double scale) const {
        return {x / scale, y / scale};
    }
    constexpr bool operator==(const Point &o) const {
        return (x == o.x) && (y == o.y);
    }
    constexpr Point &operator+=(const Point &o) {
        x += o.x;
        y += o.y;
        return *this;
    }
    Point &operator*=(const double scale) {
        x *= scale;
        y *= scale;
        return *this;
    }
    Point &operator/=(const double scale) {
        x /= scale;
        y /= scale;
        return *this;
    }
};

class ArmIO {                              // simulated plant here; EtherCAT on a real robot
public:
    virtual ~ArmIO() = default;
    virtual bool read(Joints& measured) = 0;           // false = invalid reading
    virtual void write(const std::array<double, 2>& torque_nm) = 0;
    virtual void set_brakes(bool engaged) = 0;         // SafeHold with an invalid sensor
    virtual void step(double dt) = 0;                  // advances the simulation only
};

class HandSource {                         // synthetic surgeon motion here; console on a real robot
public:
    virtual ~HandSource() = default;
    virtual bool latest(Point& hand, bool& engaged) = 0;   // false = no fresh data
    virtual void step(double dt) = 0;                      // advances the simulation only
};

struct LogRecord {                         // trivially copyable, pushed every cycle
    std::uint64_t tick;                    // scheduled period; a jump means missed cycles
    double hand_x, hand_y;                 // console space
    double raw_x, raw_y;                   // scaled target before the tremor filter
    double target_x, target_y, tip_x, tip_y;
    double q1, q2, q1_cmd, q2_cmd, tau1, tau2;
    double lateness_us, prev_step_us;      // this cycle's step time is unknown at push time
    std::uint8_t state;  std::uint8_t fault_flags;
};
static_assert(std::is_trivially_copyable_v<LogRecord>);
