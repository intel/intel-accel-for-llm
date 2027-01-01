// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// The C side of kvinf's top-k predictor (internal/kvinf/kvinf/topk): what it runs often
// enough, or off the forward, to be worth C. For now the SegStore ranking.
//
// predictor_segstore_select: the ranking of a SegStore refresh (swap.py; topk/rank.py's
// select_numpy is the numpy twin and the oracle of the tests), for every layer of one request
// at once. It runs on kvinf's ranking thread with the GIL released, so its cost is off vLLM's
// forward; single-threaded on purpose (an OpenMP team of its own would compete with the encode
// queue's under OMP_THREAD_LIMIT).
//
// Per layer p, with M rows holding request-relative segs and n candidate segs scored:
//   residents   rows whose seg is among the candidates keep its score, other rows score -inf;
//               a resident seg is no candidate
//   rows        the rows not in flight, weakest first (score, then row index)
//   candidates  the segs scoring above `floor`, best first (score descending, then index)
//   k           the longest prefix where candidate j beats row j's bar = res + H * |res|
//               (-inf for an empty row: anyone takes it); both sides are sorted, so the
//               prefix is all there is
// Candidate column j is seg first_seg + j of block table[j / spb]. Returns rows (P, M), segs
// (P, M), blocks (P, M), count (P,): the first count[p] triples of layer p. `scores` may be a
// column slice of a wider row-major array (stride(1) == 1).
//
// predictor_segstore_apply brings such a choice into the live tables (the main thread, at a
// step boundary): triples whose row went into flight since the snapshot are dropped (the rest
// compacted in place, count updated), the rows take their segs and go into flight; returns
// the flat store_row indices (invalid_base + p * max_segs + seg) of the segs the rows held,
// to unmap.

#include <torch/extension.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace {

void check(const torch::Tensor &t, torch::ScalarType type, int dim, const char *what, bool contiguous = true) {
    if (!t.is_cpu() || t.dim() != dim || t.scalar_type() != type || (contiguous && !t.is_contiguous()))
        throw std::invalid_argument(std::string("predictor: ") + what + " must be a " +
                                    (contiguous ? "contiguous " : "") + std::to_string(dim) + "-D " +
                                    torch::toString(type) + " CPU tensor");
}

} // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
predictor_segstore_select(const torch::Tensor &scores, const torch::Tensor &resident, const torch::Tensor &inflight,
                          const torch::Tensor &table, int64_t spb, int64_t first_seg, double floor, double hysteresis) {
    check(scores, torch::kFloat, 2, "scores", false);
    check(resident, torch::kInt64, 2, "resident");
    check(inflight, torch::kBool, 2, "inflight");
    check(table, torch::kInt64, 1, "table");
    const int64_t P = scores.size(0), n = scores.size(1), M = resident.size(1), row_stride = scores.stride(0);
    if (scores.stride(1) != 1)
        throw std::invalid_argument("predictor_segstore_select: scores rows must be contiguous");
    if (resident.size(0) != P || inflight.size(0) != P || inflight.size(1) != M)
        throw std::invalid_argument("predictor_segstore_select: resident and inflight must be (P, M) for scores (P, n)");
    if (spb <= 0 || table.numel() * spb < n)
        throw std::invalid_argument("predictor_segstore_select: table must cover n / spb blocks");
    auto rows = torch::zeros({P, M}, torch::kInt64);
    auto segs = torch::zeros({P, M}, torch::kInt64);
    auto blocks = torch::zeros({P, M}, torch::kInt64);
    auto count = torch::zeros({P}, torch::kInt64);
    const float *score = scores.data_ptr<float>();
    const int64_t *res = resident.data_ptr<int64_t>();
    const bool *pinned = inflight.data_ptr<bool>();
    const int64_t *tab = table.data_ptr<int64_t>();
    int64_t *out_rows = rows.data_ptr<int64_t>(), *out_segs = segs.data_ptr<int64_t>();
    int64_t *out_blocks = blocks.data_ptr<int64_t>(), *out_count = count.data_ptr<int64_t>();
    const float inf = std::numeric_limits<float>::infinity();
    const float h = static_cast<float>(hysteresis), fl = static_cast<float>(floor);
    {
        pybind11::gil_scoped_release release;
        std::vector<char> excluded(n);
        std::vector<float> res_score(M);
        std::vector<int64_t> order(M), picks;
        picks.reserve(n);
        for (int64_t p = 0; p < P; p++) {
            const float *s = score + p * row_stride;
            const int64_t *r = res + p * M;
            const bool *pin = pinned + p * M;
            std::fill(excluded.begin(), excluded.end(), 0);
            for (int64_t m = 0; m < M; m++) {
                const int64_t pos = r[m] - first_seg;
                const bool present = r[m] >= 0 && pos >= 0 && pos < n;
                res_score[m] = present ? s[pos] : -inf;
                if (present)
                    excluded[pos] = 1;
            }
            // Rows not in flight, weakest first.
            order.clear();
            for (int64_t m = 0; m < M; m++)
                if (!pin[m])
                    order.push_back(m);
            std::stable_sort(order.begin(), order.end(),
                             [&](int64_t a, int64_t b) { return res_score[a] < res_score[b]; });
            // Candidates above the floor, best first; only the top M matter.
            picks.clear();
            for (int64_t j = 0; j < n; j++)
                if (s[j] > fl && !excluded[j])
                    picks.push_back(j);
            auto better = [&](int64_t a, int64_t b) { return s[a] > s[b] || (s[a] == s[b] && a < b); };
            if (static_cast<int64_t>(picks.size()) > M) {
                std::nth_element(picks.begin(), picks.begin() + M, picks.end(), better);
                picks.resize(M);
            }
            std::sort(picks.begin(), picks.end(), better);
            const int64_t limit = std::min<int64_t>(picks.size(), order.size());
            int64_t k = 0;
            for (; k < limit; k++) {
                const float cur = res_score[order[k]];
                const float bar = std::isfinite(cur) ? cur + h * std::fabs(cur) : cur;
                if (!(s[picks[k]] > bar))
                    break;
            }
            std::copy(order.begin(), order.begin() + k, out_rows + p * M);
            for (int64_t j = 0; j < k; j++) {
                out_segs[p * M + j] = first_seg + picks[j];
                out_blocks[p * M + j] = tab[picks[j] / spb];
            }
            out_count[p] = k;
        }
    }
    return {rows, segs, blocks, count};
}

torch::Tensor predictor_segstore_apply(torch::Tensor resident, torch::Tensor inflight, torch::Tensor rows, torch::Tensor segs,
                                       torch::Tensor blocks, torch::Tensor count, int64_t invalid_base, int64_t max_segs) {
    check(resident, torch::kInt64, 2, "resident");
    check(inflight, torch::kBool, 2, "inflight");
    check(rows, torch::kInt64, 2, "rows");
    check(segs, torch::kInt64, 2, "segs");
    check(blocks, torch::kInt64, 2, "blocks");
    check(count, torch::kInt64, 1, "count");
    const int64_t P = resident.size(0), M = resident.size(1);
    if (inflight.sizes() != resident.sizes() || rows.sizes() != resident.sizes() || segs.sizes() != resident.sizes() ||
        blocks.sizes() != resident.sizes() || count.numel() != P)
        throw std::invalid_argument("predictor_segstore_apply: every table must be (P, M), count (P,)");
    int64_t *res = resident.data_ptr<int64_t>(), *r = rows.data_ptr<int64_t>(), *sg = segs.data_ptr<int64_t>();
    int64_t *bl = blocks.data_ptr<int64_t>(), *cnt = count.data_ptr<int64_t>();
    bool *pin = inflight.data_ptr<bool>();
    std::vector<int64_t> old;
    for (int64_t p = 0; p < P; p++) {
        int64_t kept = 0;
        for (int64_t j = 0; j < cnt[p]; j++) {
            const int64_t row = r[p * M + j];
            if (pin[p * M + row])
                continue;  // taken by a ranking applied since this one's snapshot
            if (res[p * M + row] >= 0)
                old.push_back(invalid_base + p * max_segs + res[p * M + row]);
            res[p * M + row] = sg[p * M + j];
            pin[p * M + row] = true;
            r[p * M + kept] = row;
            sg[p * M + kept] = sg[p * M + j];
            bl[p * M + kept] = bl[p * M + j];
            kept++;
        }
        cnt[p] = kept;
    }
    auto out = torch::empty({static_cast<int64_t>(old.size())}, torch::kInt64);
    std::copy(old.begin(), old.end(), out.data_ptr<int64_t>());
    return out;
}
