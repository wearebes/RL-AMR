// Shared one-ring active submesh for the Mesquite-based methods (prcg.cpp, smart_laplacian.cpp).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace mesh_smoothing {

// Triangles incident to at least one free vertex, plus their vertices, in ascending
// global vertex order and original element order.
struct ActiveSubmesh {
    std::vector<int64_t> sub_to_global;
    std::vector<double> x;               // interleaved xyz, modified in place by Mesquite
    std::vector<int> fixed;              // 1 = fixed, 0 = free
    std::vector<unsigned long> conn;     // 3 per triangle, submesh indices
    std::vector<size_t> free_slots;

    size_t num_vertices() const { return sub_to_global.size(); }
    size_t num_elements() const { return conn.size() / 3; }
};

// Returns false when no triangle touches a free vertex.
inline bool build_active_submesh(int64_t nv, const double* x, int64_t ne, const int64_t* tri,
                                 const unsigned char* is_free, ActiveSubmesh& sub) {
    std::vector<unsigned char> in_sub(static_cast<size_t>(nv), 0);
    std::vector<int64_t> active_tris;
    for (int64_t e = 0; e < ne; ++e) {
        const int64_t a = tri[3 * e], b = tri[3 * e + 1], c = tri[3 * e + 2];
        if (is_free[a] || is_free[b] || is_free[c]) {
            active_tris.push_back(e);
            in_sub[static_cast<size_t>(a)] = 1;
            in_sub[static_cast<size_t>(b)] = 1;
            in_sub[static_cast<size_t>(c)] = 1;
        }
    }
    if (active_tris.empty()) return false;

    std::vector<unsigned long> global_to_sub(static_cast<size_t>(nv), 0);
    sub.sub_to_global.clear();
    for (int64_t i = 0; i < nv; ++i) {
        if (in_sub[static_cast<size_t>(i)]) {
            global_to_sub[static_cast<size_t>(i)] = static_cast<unsigned long>(sub.sub_to_global.size());
            sub.sub_to_global.push_back(i);
        }
    }

    const size_t sub_nv = sub.sub_to_global.size();
    sub.x.resize(3 * sub_nv);
    sub.fixed.assign(sub_nv, 1);
    sub.free_slots.clear();
    for (size_t s = 0; s < sub_nv; ++s) {
        const int64_t g = sub.sub_to_global[s];
        std::memcpy(&sub.x[3 * s], x + 3 * g, 3 * sizeof(double));
        if (is_free[g]) {
            sub.fixed[s] = 0;
            sub.free_slots.push_back(s);
        }
    }

    const size_t sub_ne = active_tris.size();
    sub.conn.resize(3 * sub_ne);
    for (size_t k = 0; k < sub_ne; ++k) {
        const int64_t e = active_tris[k];
        sub.conn[3 * k] = global_to_sub[static_cast<size_t>(tri[3 * e])];
        sub.conn[3 * k + 1] = global_to_sub[static_cast<size_t>(tri[3 * e + 1])];
        sub.conn[3 * k + 2] = global_to_sub[static_cast<size_t>(tri[3 * e + 2])];
    }
    return true;
}

// Copies optimized free vertices back to x. Returns false (x untouched) on nonfinite output.
// Inversion acceptance is done once for all methods in smoothing.cpp.
inline bool commit_active_submesh(const ActiveSubmesh& sub, double* x) {
    for (size_t s : sub.free_slots) {
        if (!std::isfinite(sub.x[3 * s]) || !std::isfinite(sub.x[3 * s + 1]) ||
            !std::isfinite(sub.x[3 * s + 2])) {
            return false;
        }
    }
    for (size_t s : sub.free_slots) {
        std::memcpy(x + 3 * sub.sub_to_global[s], &sub.x[3 * s], 3 * sizeof(double));
    }
    return true;
}

}  // namespace mesh_smoothing
