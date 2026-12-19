#pragma once

#include <atomic>
#include <cstddef>

template<class T, std::size_t N>
class SpscQueue {
    static_assert(N > 0 && (N & (N - 1)) == 0, "N must be a power of 2");
    private:
        T data_[N];
        static constexpr std::size_t capacity_ = N;
        alignas(64) std::atomic<std::size_t> head_{0};  // consumer advances (read)
        std::atomic<std::size_t> received_{0};
        alignas(64) std::atomic<std::size_t> tail_{0};  // producer advances (write)
        std::atomic<std::size_t> dropped_{0};

    public:
        SpscQueue() = default;
        bool try_push(const T& v) {
            const std::size_t t = tail_.load(std::memory_order_relaxed);
            const std::size_t h = head_.load(std::memory_order_acquire);
            if (t - h == capacity_) {
                dropped_.fetch_add(1, std::memory_order_relaxed);
                return false;
            }
            data_[t & (N - 1)] = v;
            tail_.store(t + 1, std::memory_order_release);
            return true;
        }
        bool try_pop(T& o) {
            const std::size_t h = head_.load(std::memory_order_relaxed);
            const std::size_t t = tail_.load(std::memory_order_acquire);
            if (h == t) {
                return false;
            }
            received_.fetch_add(1, std::memory_order_relaxed);
            o = data_[h & (N - 1)];
            head_.store(h + 1, std::memory_order_release);
            return true;
        }
        std::size_t get_received() const {
            return received_.load(std::memory_order_acquire);
        }
        std::size_t get_dropped() const {
            return dropped_.load(std::memory_order_acquire);
        }
};
