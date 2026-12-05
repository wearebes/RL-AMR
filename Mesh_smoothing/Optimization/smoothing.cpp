// Part 4 (Unified Caller): Initial quality_threshold scan + dispatch to
//   method = 0: Mesquite PR-CG (prcg.cpp)
//   method = 1: Mesquite Smart Laplacian (smart_laplacian.cpp)
//   method = 2: VASONet C++ model (vasonet_model.cpp)

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

// Implemented in prcg.cpp, smart_laplacian.cpp, and vasonet_model.cpp
int run_mesquite_prcg(int64_t nv, double* x, int64_t ne, const int64_t* tri,
                      const unsigned char* is_free, int32_t inner_limit, int32_t outer_limit,
                      double delta, double alpha, std::string& err_msg);

int run_mesquite_smart_laplacian(int64_t nv, double* x, int64_t ne, const int64_t* tri,
                                 const unsigned char* is_free, int32_t outer_limit,
                                 std::string& err_msg);

int run_vasonet_model(const char* weights_path, int64_t nv, double* x, int64_t ne,
                      const int64_t* tri, const unsigned char* is_free,
                      int32_t outer_limit, std::string& err_msg);

namespace {

constexpr double kTwoSqrt3 = 3.4641016151377545870548926830117447338856105076207612561116139589;

// Ordinary Mean Ratio in [0, 1] (<= 0 when inverted/degenerate)
inline bool tri_mean_ratio_xy(const double* x, int64_t a, int64_t b, int64_t c,
                              double& det, double& q) {
    const double* p0 = x + 3 * a;
    const double* p1 = x + 3 * b;
    const double* p2 = x + 3 * c;
    const double e01x = p1[0] - p0[0], e01y = p1[1] - p0[1];
    const double e12x = p2[0] - p1[0], e12y = p2[1] - p1[1];
    const double e20x = p0[0] - p2[0], e20y = p0[1] - p2[1];
    det = e01x * (p2[1] - p0[1]) - e01y * (p2[0] - p0[0]);
    const double denom = e01x * e01x + e01y * e01y
                       + e12x * e12x + e12y * e12y
                       + e20x * e20x + e20y * e20y;
    if (!std::isfinite(det) || !std::isfinite(denom) || !(denom > 0.0)) {
        q = 0.0;
        return false;
    }
    q = kTwoSqrt3 * det / denom;
    return std::isfinite(q);
}

bool valid_vertices_and_plane(int64_t nv, const double* x) {
    if (!x || nv <= 0) return false;
    const double plane_z = x[2];
    for (int64_t i = 0; i < nv; ++i) {
        if (!std::isfinite(x[3 * i]) || !std::isfinite(x[3 * i + 1]) ||
            !std::isfinite(x[3 * i + 2]) || x[3 * i + 2] != plane_z) {
            return false;
        }
    }
    return true;
}

}  // namespace

extern "C" {

struct SmoothStats {
    int64_t selected;
    double seconds;
    int64_t rejected;   // 1 if the method's result was discarded by the inversion check
};

int mesh_smooth(
    int64_t nv, double* x,
    int64_t ne, const int64_t* tri,
    const int32_t* fixed,
    int32_t method,          // 0 = prcg, 1 = smart_laplacian, 2 = vasonet
    double quality_threshold,
    int64_t budget,          // <= 0 means no cap
    int32_t inner_limit,
    int32_t outer_limit,
    double delta,
    double alpha,
    const char* weights_path,
    SmoothStats* stats,
    char* error, uint64_t error_size) {
    if (stats) std::memset(stats, 0, sizeof(*stats));
    if (error && error_size > 0) error[0] = 0;

    auto fail = [&](int code, const std::string& msg) {
        if (error && error_size > 0) {
            std::snprintf(error, static_cast<size_t>(error_size), "%s", msg.c_str());
        }
        return code;
    };

    if (!tri || ne <= 0 || !fixed || !valid_vertices_and_plane(nv, x) ||
        method < 0 || method > 2 || outer_limit < 1 ||
        !std::isfinite(quality_threshold) || quality_threshold < 0.0 || quality_threshold > 1.0) {
        return fail(3, "Invalid arguments to mesh_smooth");
    }

    // 1. Unified initial quality_threshold scan (ordinary Mean Ratio)
    std::vector<unsigned char> candidate(static_cast<size_t>(nv), 0);
    std::vector<unsigned char> positive(static_cast<size_t>(ne), 0);
    for (int64_t e = 0; e < ne; ++e) {
        const int64_t a = tri[3 * e], b = tri[3 * e + 1], c = tri[3 * e + 2];
        if (a < 0 || a >= nv || b < 0 || b >= nv || c < 0 || c >= nv) {
            return fail(3, "Out-of-range triangle connectivity");
        }
        double det = 0.0, q = 0.0;
        const bool ok = tri_mean_ratio_xy(x, a, b, c, det, q);
        positive[static_cast<size_t>(e)] = (ok && det > 0.0) ? 1 : 0;
        if (quality_threshold >= 1.0 || !ok || det <= 0.0 || q < quality_threshold) {
            candidate[static_cast<size_t>(a)] = 1;
            candidate[static_cast<size_t>(b)] = 1;
            candidate[static_cast<size_t>(c)] = 1;
        }
    }

    const int64_t cap = (budget > 0) ? budget : nv;
    std::vector<unsigned char> is_free(static_cast<size_t>(nv), 0);
    int64_t selected = 0;
    for (int64_t i = 0; i < nv && selected < cap; ++i) {
        if (candidate[static_cast<size_t>(i)] && !fixed[i]) {
            is_free[static_cast<size_t>(i)] = 1;
            ++selected;
        }
    }
    if (stats) stats->selected = selected;
    if (selected == 0) return 0;

    // Unified acceptance data: free-vertex positions and the triangles that can move.
    std::vector<int64_t> free_ids;
    free_ids.reserve(static_cast<size_t>(selected));
    std::vector<double> saved;
    saved.reserve(3 * static_cast<size_t>(selected));
    for (int64_t i = 0; i < nv; ++i) {
        if (is_free[static_cast<size_t>(i)]) {
            free_ids.push_back(i);
            saved.insert(saved.end(), x + 3 * i, x + 3 * i + 3);
        }
    }
    std::vector<int64_t> guarded;  // triangles positive before and touching a free vertex
    for (int64_t e = 0; e < ne; ++e) {
        const int64_t a = tri[3 * e], b = tri[3 * e + 1], c = tri[3 * e + 2];
        if (positive[static_cast<size_t>(e)] &&
            (is_free[static_cast<size_t>(a)] || is_free[static_cast<size_t>(b)] || is_free[static_cast<size_t>(c)])) {
            guarded.push_back(e);
        }
    }

    // 2. Dispatch to the chosen C++ method
    std::string err_msg;
    const auto started = std::chrono::steady_clock::now();
    int status = 0;
    if (method == 0) {
        status = run_mesquite_prcg(nv, x, ne, tri, is_free.data(),
                                   inner_limit, outer_limit, delta, alpha, err_msg);
    } else if (method == 1) {
        status = run_mesquite_smart_laplacian(nv, x, ne, tri, is_free.data(),
                                              outer_limit, err_msg);
    } else {
        status = run_vasonet_model(weights_path, nv, x, ne, tri, is_free.data(),
                                   outer_limit, err_msg);
    }
    if (stats) {
        stats->seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    }
    if (status != 0) return fail(status, err_msg);

    // 3. Unified inversion check for every method: no previously positive triangle may
    //    become degenerate or inverted. Otherwise restore all free vertices.
    for (int64_t e : guarded) {
        double det = 0.0, q = 0.0;
        const bool ok = tri_mean_ratio_xy(x, tri[3 * e], tri[3 * e + 1], tri[3 * e + 2], det, q);
        if (!ok || !(det > 0.0)) {
            for (size_t k = 0; k < free_ids.size(); ++k) {
                std::memcpy(x + 3 * free_ids[k], &saved[3 * k], 3 * sizeof(double));
            }
            if (stats) stats->rejected = 1;
            break;
        }
    }
    return 0;
}

}  // extern "C"
