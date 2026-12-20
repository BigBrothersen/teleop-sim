#pragma once

#include "interfaces.hpp"
#include "filters.hpp"
#include <cmath>

struct MapperOutput {
    Point raw;
    Point target;
};

class TeleopMapper {
    private:
        Point hand_anchor_ = {};    // hand anchor
        Point tip_anchor_ = {};     // tip anchor
        MapperOutput last_ = {};           // last poistion
        double scale_;
        MovingAverage<100> filter_x_;
        MovingAverage<100> filter_y_;
    public:
        explicit TeleopMapper(double scale) : scale_(scale) {}
        bool engage(Point hand, Point tip) {
            if (!std::isfinite(hand.x) || !std::isfinite(hand.y) || !std::isfinite(tip.x) || !std::isfinite(tip.y)) {
                return false;
            }
            hand_anchor_ = hand;
            tip_anchor_ = tip;
            last_ = {tip, tip};
            filter_x_.reset();
            filter_y_.reset();
            return true;
        }
        MapperOutput update(Point hand) {
            if (!std::isfinite(hand.x) || !std::isfinite(hand.y)) return last_;
            Point raw = tip_anchor_ + (hand - hand_anchor_) * scale_;
            double target_x = filter_x_.update(raw.x);
            double target_y = filter_y_.update(raw.y);
            Point target{target_x, target_y};
            last_ = {raw, target};
            return last_;
        }

};