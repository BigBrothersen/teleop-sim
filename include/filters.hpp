#pragma once

#include <array>
#include <cmath>

class Filter {
    public:
        virtual ~Filter() = default;
        virtual double update(double x) = 0;
        virtual void reset() = 0;
};

class LowPassFilter : public Filter {
    private:
        const double alpha_;
        double y_;
        bool init_;
    public:
        explicit LowPassFilter(double alpha) : alpha_(alpha), init_(true) {}
        double update(double x) override {
            if (init_) {
                y_ = x;
                init_ = false;
            }
            y_ = y_ + alpha_ * (x - y_);
            return y_;
        }
        void reset() override {
            y_ = 0;
            init_ = true;
        }
};

template <int N>
class MovingAverage : public Filter {
    static_assert(N > 0, "Size must be positive");
    private:
        unsigned int size_;              // Current size
        unsigned int idx_;               // Index to replace
        double sum_;                    // Current running sum
        std::array<double, N> storage_{};    // Numbers inside of the window
    public:
        explicit MovingAverage() : size_(0), idx_(0), sum_(0.0) {}
        double update(double x) override {
            if (size_ < N) {
                storage_[size_] = x;
                sum_ += x;
                size_++;
                return sum_ / size_;
            }
            sum_ -= storage_[idx_];
            storage_[idx_++] = x;
            sum_ += x;
            if (idx_ == N) idx_ = 0;
            return sum_ / size_;
        }
        void reset() override {
            idx_ = 0;
            size_ = 0;
            sum_ = 0.0;
        }
};