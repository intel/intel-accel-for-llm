// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "kv_pool.h"
#include "task_queue.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <iostream>
#include <limits>
#include <list>
#include <mutex>
#include <string>
#include <vector>

#include <sqlite3.h>

#define SQLITE_CHECK(call)                                                                         \
    do {                                                                                           \
        int rc_ = (call);                                                                          \
        if (rc_ != SQLITE_OK) {                                                                    \
            fprintf(stderr, "SQLite error %s:%d: %s returned %d\n", __FILE__, __LINE__, #call,     \
                    rc_);                                                                          \
            abort();                                                                               \
        }                                                                                          \
    } while (0)

#define SQLITE_CHECK_DONE(call)                                                                    \
    do {                                                                                           \
        int rc_ = (call);                                                                          \
        if (rc_ != SQLITE_DONE) {                                                                  \
            fprintf(stderr, "SQLite error %s:%d: %s returned %d\n", __FILE__, __LINE__, #call,     \
                    rc_);                                                                          \
            abort();                                                                               \
        }                                                                                          \
    } while (0)

namespace kv_pool {

namespace {

double now_seconds() {
    // Wall clock: comparable with Python time.time() and across restarts.
    auto now = std::chrono::system_clock::now();
    return std::chrono::duration<double>(now.time_since_epoch()).count();
}

// Rows of one batch get strictly increasing timestamps (1 us apart, ~4 double ulps at epoch
// scale) so that Record::evict's timestamp cut can stop inside a batch instead of taking all of it.
constexpr double kRowStep = 1e-6;

} // namespace

class Record::Impl {
  public:
    Impl(const std::string &sqlite_path, bool cleanup_unpersisted)
        : sqlite_path_(sqlite_path), db_(nullptr), stmt_(nullptr), queue_("TZ-REC") {

        int rc = sqlite3_open(sqlite_path_.c_str(), &db_);
        if (rc != SQLITE_OK) {
            std::string err = "[Record] Failed to open SQLite: " + std::string(sqlite3_errmsg(db_));
            throw std::runtime_error(err);
        }

        SQLITE_CHECK(sqlite3_exec(db_, "PRAGMA journal_mode=WAL", nullptr, nullptr, nullptr));
        SQLITE_CHECK(sqlite3_exec(db_, "PRAGMA synchronous=OFF", nullptr, nullptr, nullptr));
        SQLITE_CHECK(sqlite3_exec(db_, "PRAGMA cache_size=-1048576", nullptr, nullptr, nullptr));
        SQLITE_CHECK(sqlite3_exec(db_, "PRAGMA temp_store=MEMORY", nullptr, nullptr, nullptr));
        SQLITE_CHECK(sqlite3_exec(db_, "PRAGMA mmap_size=1073741824", nullptr, nullptr, nullptr));
        sqlite3_busy_timeout(db_, 60000);

        const char *create_sql = "CREATE TABLE IF NOT EXISTS chunks ("
                                 "  chunk_label TEXT PRIMARY KEY,"
                                 "  last_access REAL,"
                                 "  persisted INTEGER DEFAULT 0"
                                 ");"
                                 "CREATE INDEX IF NOT EXISTS chunks_lru ON chunks(last_access)";
        rc = sqlite3_exec(db_, create_sql, nullptr, nullptr, nullptr);
        if (rc != SQLITE_OK) {
            std::string err =
                "[Record] Failed to create table: " + std::string(sqlite3_errmsg(db_));
            sqlite3_close(db_);
            throw std::runtime_error(err);
        }

        if (cleanup_unpersisted) {
            int changes_before = sqlite3_total_changes(db_);
            SQLITE_CHECK(sqlite3_exec(db_, "DELETE FROM chunks WHERE persisted = 0", nullptr,
                                      nullptr, nullptr));
            int deleted = sqlite3_total_changes(db_) - changes_before;
            if (deleted > 0) {
                std::cerr << "[Record] Cleaned up " << deleted
                          << " unpersisted records from previous run" << std::endl;
            }
        }

        const char *insert_sql =
            "INSERT OR REPLACE INTO chunks (chunk_label, last_access, persisted) VALUES (?, ?, 0)";
        SQLITE_CHECK(sqlite3_prepare_v2(db_, insert_sql, -1, &stmt_, nullptr));
        SQLITE_CHECK(sqlite3_prepare_v2(db_,
                                        "UPDATE chunks SET last_access = ? WHERE chunk_label = ?",
                                        -1, &touch_stmt_, nullptr));
        SQLITE_CHECK(sqlite3_prepare_v2(db_, "SELECT 1 FROM chunks WHERE chunk_label = ?", -1,
                                        &has_stmt_, nullptr));
        SQLITE_CHECK(sqlite3_prepare_v2(db_, "SELECT persisted FROM chunks WHERE chunk_label = ?",
                                        -1, &is_persisted_stmt_, nullptr));

        queue_.init();
    }

    ~Impl() { shutdown(); }

    void submit(const std::string &label, const std::vector<std::string> &chunk_labels) {
        std::lock_guard<std::mutex> lock(operation_mutex_);
        auto group_keys = make_group_keys(label, chunk_labels);

        auto future = queue_.submit([this, group_keys = std::move(group_keys)]() {
            double current_time = now_seconds();

            SQLITE_CHECK(sqlite3_exec(db_, "BEGIN TRANSACTION", nullptr, nullptr, nullptr));

            constexpr size_t batch_size = 900;
            for (size_t i = 0; i < group_keys.size(); i += batch_size) {
                size_t end = std::min(i + batch_size, group_keys.size());
                for (size_t j = i; j < end; j++) {
                    sqlite3_reset(stmt_);
                    sqlite3_bind_text(stmt_, 1, group_keys[j].c_str(), -1, SQLITE_TRANSIENT);
                    sqlite3_bind_double(stmt_, 2, current_time + j * kRowStep);

                    SQLITE_CHECK_DONE(sqlite3_step(stmt_));
                }
            }

            SQLITE_CHECK(sqlite3_exec(db_, "COMMIT", nullptr, nullptr, nullptr));
        });

        track_future_locked(std::move(future));
    }

    // Async like submit(); rows that do not exist are left alone.
    void touch(const std::string &label, const std::vector<std::string> &chunk_labels) {
        std::lock_guard<std::mutex> lock(operation_mutex_);
        touch_locked(make_group_keys(label, chunk_labels));
    }

    // Rows with last_access > after are DDR-resident; returns the evicted group keys and the new cut.
    // Up to max_count rows older than `before` (the lease); if fewer than min_count qualify, the
    // oldest rows are taken regardless of `before` until min_count is reached.
    std::pair<std::vector<std::string>, double> evict(double after, double before, size_t max_count,
                                                      size_t min_count) {
        std::lock_guard<std::mutex> lock(operation_mutex_);
        sync_locked();
        assert(db_ && "[Record] db_ must not be null");

        // Rows sharing the cut timestamp are selected together (see kvstore.py evicted_until);
        // submit/touch keep timestamps distinct within a batch so this is the rare case.
        const char *until_sql = "SELECT MAX(last_access) FROM "
                                "(SELECT last_access FROM chunks "
                                " WHERE last_access > ? AND last_access < ? "
                                " ORDER BY last_access LIMIT ?)";
        const char *select_sql =
            "SELECT chunk_label FROM chunks WHERE last_access > ? AND last_access <= ?";
        const char *delete_sql = "DELETE FROM chunks "
                                 "WHERE last_access > ? AND last_access <= ? AND persisted = 0";

        SQLITE_CHECK(sqlite3_exec(db_, "BEGIN IMMEDIATE", nullptr, nullptr, nullptr));

        auto cut = [&](double upper, size_t limit) {
            sqlite3_stmt *stmt = nullptr;
            SQLITE_CHECK(sqlite3_prepare_v2(db_, until_sql, -1, &stmt, nullptr));
            sqlite3_bind_double(stmt, 1, after);
            sqlite3_bind_double(stmt, 2, upper);
            sqlite3_bind_int64(stmt, 3, (sqlite3_int64)limit);
            double until = after;
            if (sqlite3_step(stmt) == SQLITE_ROW && sqlite3_column_type(stmt, 0) != SQLITE_NULL) {
                until = sqlite3_column_double(stmt, 0);
            }
            sqlite3_finalize(stmt);
            return until;
        };

        double until = cut(before, max_count);
        if (min_count > 0) {
            // Sorted by last_access, the leased rows are a prefix: when fewer than min_count rows
            // are past the lease, the min_count-th oldest row (lease ignored) lies beyond `until`.
            until = std::max(until, cut(std::numeric_limits<double>::max(),
                                        std::min(min_count, max_count)));
        }

        std::vector<std::string> keys;
        sqlite3_stmt *stmt = nullptr;
        if (until > after) {
            SQLITE_CHECK(sqlite3_prepare_v2(db_, select_sql, -1, &stmt, nullptr));
            sqlite3_bind_double(stmt, 1, after);
            sqlite3_bind_double(stmt, 2, until);
            while (sqlite3_step(stmt) == SQLITE_ROW) {
                const char *text = (const char *)sqlite3_column_text(stmt, 0);
                if (text)
                    keys.emplace_back(text);
            }
            sqlite3_finalize(stmt);

            SQLITE_CHECK(sqlite3_prepare_v2(db_, delete_sql, -1, &stmt, nullptr));
            sqlite3_bind_double(stmt, 1, after);
            sqlite3_bind_double(stmt, 2, until);
            SQLITE_CHECK_DONE(sqlite3_step(stmt));
            sqlite3_finalize(stmt);
        }

        SQLITE_CHECK(sqlite3_exec(db_, "COMMIT", nullptr, nullptr, nullptr));
        return {std::move(keys), until};
    }

    void mark_persisted(const std::vector<std::string> &chunk_labels) {
        if (chunk_labels.empty())
            return;
        std::lock_guard<std::mutex> lock(operation_mutex_);

        auto future = queue_.submit([this, chunk_labels = chunk_labels]() {
            SQLITE_CHECK(sqlite3_exec(db_, "PRAGMA synchronous=NORMAL", nullptr, nullptr, nullptr));

            sqlite3_stmt *update_stmt = nullptr;
            const char *update_sql = "UPDATE chunks SET persisted = 1 WHERE chunk_label = ?";

            SQLITE_CHECK(sqlite3_prepare_v2(db_, update_sql, -1, &update_stmt, nullptr));
            SQLITE_CHECK(sqlite3_exec(db_, "BEGIN TRANSACTION", nullptr, nullptr, nullptr));

            for (const auto &gk : chunk_labels) {
                sqlite3_reset(update_stmt);
                sqlite3_bind_text(update_stmt, 1, gk.c_str(), -1, SQLITE_TRANSIENT);

                SQLITE_CHECK_DONE(sqlite3_step(update_stmt));
            }

            SQLITE_CHECK(sqlite3_exec(db_, "COMMIT", nullptr, nullptr, nullptr));
            sqlite3_finalize(update_stmt);

            SQLITE_CHECK(sqlite3_exec(db_, "PRAGMA synchronous=OFF", nullptr, nullptr, nullptr));
        });

        track_future_locked(std::move(future));
        sync_locked();
    }

    void remove(const std::vector<std::string> &chunk_labels) {
        if (chunk_labels.empty())
            return;
        std::lock_guard<std::mutex> lock(operation_mutex_);

        auto future = queue_.submit([this, chunk_labels]() {
            sqlite3_stmt *delete_stmt = nullptr;
            const char *delete_sql = "DELETE FROM chunks WHERE chunk_label = ?";

            SQLITE_CHECK(sqlite3_prepare_v2(db_, delete_sql, -1, &delete_stmt, nullptr));
            SQLITE_CHECK(sqlite3_exec(db_, "BEGIN TRANSACTION", nullptr, nullptr, nullptr));

            for (const auto &label : chunk_labels) {
                sqlite3_reset(delete_stmt);
                sqlite3_bind_text(delete_stmt, 1, label.c_str(), -1, SQLITE_TRANSIENT);

                SQLITE_CHECK_DONE(sqlite3_step(delete_stmt));
            }

            SQLITE_CHECK(sqlite3_exec(db_, "COMMIT", nullptr, nullptr, nullptr));
            sqlite3_finalize(delete_stmt);
        });

        track_future_locked(std::move(future));
        sync_locked();
    }

    std::vector<bool> is_persisted(const std::vector<std::string> &chunk_labels) {
        std::lock_guard<std::mutex> lock(operation_mutex_);
        sync_locked();
        assert(db_ && "[Record] db_ must not be null");

        std::vector<bool> results(chunk_labels.size(), false);
        SQLITE_CHECK(sqlite3_exec(db_, "BEGIN", nullptr, nullptr, nullptr));
        for (size_t i = 0; i < chunk_labels.size(); i++) {
            sqlite3_reset(is_persisted_stmt_);
            sqlite3_bind_text(is_persisted_stmt_, 1, chunk_labels[i].c_str(), -1, SQLITE_TRANSIENT);
            if (sqlite3_step(is_persisted_stmt_) == SQLITE_ROW)
                results[i] = sqlite3_column_int(is_persisted_stmt_, 0) == 1;
        }
        sqlite3_reset(is_persisted_stmt_);
        SQLITE_CHECK(sqlite3_exec(db_, "COMMIT", nullptr, nullptr, nullptr));

        return results;
    }

    void sync() {
        std::lock_guard<std::mutex> lock(operation_mutex_);
        sync_locked();
    }

    std::vector<bool> has(const std::string &label, const std::vector<std::string> &chunk_labels) {
        std::lock_guard<std::mutex> lock(operation_mutex_);
        sync_locked();

        assert(db_ && "[Record] db_ must not be null");

        auto group_keys = make_group_keys(label, chunk_labels);

        std::vector<bool> results(chunk_labels.size(), false);
        std::vector<std::string> existing_keys;
        SQLITE_CHECK(sqlite3_exec(db_, "BEGIN", nullptr, nullptr, nullptr));
        for (size_t i = 0; i < group_keys.size(); i++) {
            sqlite3_reset(has_stmt_);
            sqlite3_bind_text(has_stmt_, 1, group_keys[i].c_str(), -1, SQLITE_TRANSIENT);
            if (sqlite3_step(has_stmt_) == SQLITE_ROW) {
                results[i] = true;
                existing_keys.push_back(std::move(group_keys[i]));
            }
        }
        sqlite3_reset(has_stmt_);
        SQLITE_CHECK(sqlite3_exec(db_, "COMMIT", nullptr, nullptr, nullptr));
        touch_locked(std::move(existing_keys));

        return results;
    }

    void shutdown() {
        std::lock_guard<std::mutex> lock(operation_mutex_);
        if (!db_)
            return;

        sync_locked();
        queue_.shutdown();

        if (stmt_) {
            sqlite3_finalize(stmt_);
            stmt_ = nullptr;
        }
        sqlite3_finalize(touch_stmt_);
        sqlite3_finalize(has_stmt_);
        sqlite3_finalize(is_persisted_stmt_);

        if (db_) {
            sqlite3_close(db_);
            db_ = nullptr;
        }
    }

    size_t pending_count() const {
        std::lock_guard<std::mutex> lock(operation_mutex_);
        return futures_.size();
    }

  private:
    void sync_locked() {
        std::list<std::future<void>> futures_copy = std::move(futures_);
        futures_.clear();

        std::exception_ptr first_error;
        for (auto &future : futures_copy) {
            if (!future.valid())
                continue;
            try {
                future.get();
            } catch (...) {
                if (!first_error)
                    first_error = std::current_exception();
            }
        }
        if (first_error)
            std::rethrow_exception(first_error);
    }

    void track_future_locked(std::future<void> future) {
        futures_.push_back(std::move(future));

        std::exception_ptr first_error;
        for (auto it = futures_.begin(); it != futures_.end();) {
            if (it->wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
                ++it;
                continue;
            }
            try {
                it->get();
            } catch (...) {
                if (!first_error)
                    first_error = std::current_exception();
            }
            it = futures_.erase(it);
        }
        if (first_error)
            std::rethrow_exception(first_error);
    }

    void touch_locked(std::vector<std::string> group_keys) {
        if (group_keys.empty())
            return;
        auto future = queue_.submit([this, group_keys = std::move(group_keys)]() {
            const double now = now_seconds();
            SQLITE_CHECK(sqlite3_exec(db_, "BEGIN IMMEDIATE", nullptr, nullptr, nullptr));
            for (size_t j = 0; j < group_keys.size(); j++) {
                sqlite3_reset(touch_stmt_);
                sqlite3_bind_double(touch_stmt_, 1, now + j * kRowStep);
                sqlite3_bind_text(touch_stmt_, 2, group_keys[j].c_str(), -1, SQLITE_TRANSIENT);
                SQLITE_CHECK_DONE(sqlite3_step(touch_stmt_));
            }
            SQLITE_CHECK(sqlite3_exec(db_, "COMMIT", nullptr, nullptr, nullptr));
        });
        track_future_locked(std::move(future));
    }

    std::string sqlite_path_;
    sqlite3 *db_;
    sqlite3_stmt *stmt_;
    sqlite3_stmt *touch_stmt_ = nullptr;
    sqlite3_stmt *has_stmt_ = nullptr;
    sqlite3_stmt *is_persisted_stmt_ = nullptr;
    TaskQueue queue_;

    mutable std::mutex operation_mutex_;
    std::list<std::future<void>> futures_;
};

Record::Record(const std::string &sqlite_path, bool cleanup_unpersisted)
    : impl_(std::make_unique<Impl>(sqlite_path, cleanup_unpersisted)) {}

Record::~Record() = default;

void Record::submit(const std::string &label, const std::vector<std::string> &chunk_labels) {
    impl_->submit(label, chunk_labels);
}

void Record::touch(const std::string &label, const std::vector<std::string> &chunk_labels) {
    impl_->touch(label, chunk_labels);
}

std::pair<std::vector<std::string>, double> Record::evict(double after, double before,
                                                          size_t max_count, size_t min_count) {
    return impl_->evict(after, before, max_count, min_count);
}

void Record::mark_persisted(const std::vector<std::string> &chunk_labels) {
    impl_->mark_persisted(chunk_labels);
}

void Record::remove(const std::vector<std::string> &chunk_labels) { impl_->remove(chunk_labels); }

std::vector<bool> Record::is_persisted(const std::vector<std::string> &chunk_labels) {
    return impl_->is_persisted(chunk_labels);
}

void Record::sync() { impl_->sync(); }

std::vector<bool> Record::has(const std::string &label,
                              const std::vector<std::string> &chunk_labels) {
    return impl_->has(label, chunk_labels);
}

void Record::shutdown() { impl_->shutdown(); }

size_t Record::pending_count() const { return impl_->pending_count(); }

} // namespace kv_pool
