#pragma once

#include "interfaces.hpp"

#include <cstdio>
#include <filesystem>
#include <system_error>

// Writes one LogRecord per line to a CSV file.
// This does file I/O, so the real-time control thread must never call it: that thread pushes
// records into the SPSC queue, and the logger thread calls write().
class CsvWriter {
    public:
        explicit CsvWriter(const std::filesystem::path& path) {
            std::error_code ignored;               // a missing folder shows up as a failed fopen
            if (path.has_parent_path()) {
                std::filesystem::create_directories(path.parent_path(), ignored);
            }
            file_ = std::fopen(path.string().c_str(), "w");
            if (file_ == nullptr) return;
            std::fputs("tick,hand_x,hand_y,raw_x,raw_y,target_x,target_y,tip_x,tip_y,"
                       "q1,q2,q1_cmd,q2_cmd,tau1,tau2,lateness_us,prev_step_us,state,fault_flags\n",
                       file_);
        }
        ~CsvWriter() { close(); }
        CsvWriter(const CsvWriter&) = delete;      // one owner per open file
        CsvWriter& operator=(const CsvWriter&) = delete;

        bool is_open() const { return file_ != nullptr; }

        void write(const LogRecord& r) {
            if (file_ == nullptr) return;
            std::fprintf(file_, "%llu", static_cast<unsigned long long>(r.tick));
            for (double v : {r.hand_x, r.hand_y, r.raw_x, r.raw_y, r.target_x, r.target_y,
                             r.tip_x, r.tip_y, r.q1, r.q2, r.q1_cmd, r.q2_cmd, r.tau1, r.tau2,
                             r.lateness_us, r.prev_step_us}) {
                std::fprintf(file_, ",%.9g", v);
            }
            std::fprintf(file_, ",%u,%u\n", unsigned{r.state}, unsigned{r.fault_flags});
        }

        // False if any write failed, for example because the disk is full.
        bool close() {
            if (file_ == nullptr) return false;
            const bool write_ok = std::ferror(file_) == 0;
            const bool close_ok = std::fclose(file_) == 0;
            file_ = nullptr;
            return write_ok && close_ok;
        }

    private:
        std::FILE* file_ = nullptr;
};
