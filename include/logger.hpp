#pragma once

#include "spsc_queue.hpp"
#include "interfaces.hpp"
#include "csv_writer.hpp"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <thread>

// Runs on its own thread: moves records from the queue to the CSV, so the control thread never
// touches the file.
class Logger {
    private: 
        SpscQueue<LogRecord, 1024> *queue_;
        CsvWriter *writer_;
        std::atomic<bool> done_{false};
        std::atomic<std::size_t> row_count_{0};

    public:
        explicit Logger(SpscQueue<LogRecord, 1024> &q, CsvWriter &w) : queue_(&q), writer_(&w) {}
        void drain(const LogRecord &r) {
            writer_->write(r);
            row_count_.fetch_add(1, std::memory_order_relaxed);
        }
        void run() {
            if (queue_ == nullptr || writer_ == nullptr) return;

            LogRecord row;
            while(!done_.load(std::memory_order_acquire)) {
                bool pop = false;
                while (queue_->try_pop(row)) {
                    drain(row);
                    pop = true;
                }
                if (!pop) std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            // done_ is set after the last push, so this empties whatever is left.
            while (queue_->try_pop(row)) {
                drain(row);
            }
        }

        void finish() {
            done_.store(true, std::memory_order_release);
        }

        std::size_t written() const {
            return row_count_;
        }
};
