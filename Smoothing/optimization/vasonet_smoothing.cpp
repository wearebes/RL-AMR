// Single-threaded double-precision C++ VASONet patch smoother.
// Mirrors PatchSmoother in mesh_smoothing.py with exact FP64 math and zero Python/PyTorch overhead.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <string>
#include <vector>

#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#endif

extern "C" {
struct SmoothingResult {
    int32_t status;  // 0 skipped, 1 accepted, 2 rejected, 3 invalid input, 4 exception
    int32_t called;
    int32_t selected;
    int32_t moved;
    double seconds;
};

int vasonet_smoothing_abi() { return 1; }
}

namespace {

constexpr double kTwoSqrt3 = 3.4641016151377545870548926830117447338856105076207612561116139589;

struct VASONetWeights {
    int32_t coord_width = 0;
    int32_t geo_out = 0;
    int32_t topo_out = 0;
    int32_t dec_hidden = 0;
    int32_t max_valence = 0;

    std::vector<double> geo_w;     // (geo_out, coord_width)
    std::vector<double> geo_b;     // (geo_out)
    std::vector<double> topo_lut;  // (max_valence + 1, topo_out)
    std::vector<double> dec0_w;    // (dec_hidden, geo_out + topo_out)
    std::vector<double> dec0_b;    // (dec_hidden)
    std::vector<double> dec1_w;    // (dec_hidden, dec_hidden)
    std::vector<double> dec1_b;    // (dec_hidden)
    std::vector<double> dec2_w;    // (dec_hidden, dec_hidden)
    std::vector<double> dec2_b;    // (dec_hidden)
    std::vector<double> dec3_w;    // (2, dec_hidden)
    std::vector<double> dec3_b;    // (2)

    bool load(const char* path, std::string& err) {
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            err = std::string("Cannot open VASONet weights file: ") + path;
            return false;
        }
        char magic[8] = {};
        f.read(magic, 8);
        if (!f || std::memcmp(magic, "VASONET1", 8) != 0) {
            err = "Invalid VASONet binary header";
            return false;
        }
        int32_t dims[5] = {};
        f.read(reinterpret_cast<char*>(dims), sizeof(dims));
        if (!f) {
            err = "Truncated VASONet binary header";
            return false;
        }
        coord_width = dims[0];
        geo_out = dims[1];
        topo_out = dims[2];
        dec_hidden = dims[3];
        max_valence = dims[4];
        if (coord_width <= 0 || geo_out <= 0 || topo_out <= 0 || dec_hidden <= 0 || max_valence < 3) {
            err = "Invalid VASONet dimensions in binary file";
            return false;
        }

        const size_t cat_dim = static_cast<size_t>(geo_out + topo_out);
        auto read_vec = [&](std::vector<double>& v, size_t n) -> bool {
            v.resize(n);
            f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(double)));
            return static_cast<bool>(f);
        };
        if (!read_vec(geo_w, static_cast<size_t>(geo_out) * static_cast<size_t>(coord_width)) ||
            !read_vec(geo_b, static_cast<size_t>(geo_out)) ||
            !read_vec(topo_lut, static_cast<size_t>(max_valence + 1) * static_cast<size_t>(topo_out)) ||
            !read_vec(dec0_w, static_cast<size_t>(dec_hidden) * cat_dim) ||
            !read_vec(dec0_b, static_cast<size_t>(dec_hidden)) ||
            !read_vec(dec1_w, static_cast<size_t>(dec_hidden) * static_cast<size_t>(dec_hidden)) ||
            !read_vec(dec1_b, static_cast<size_t>(dec_hidden)) ||
            !read_vec(dec2_w, static_cast<size_t>(dec_hidden) * static_cast<size_t>(dec_hidden)) ||
            !read_vec(dec2_b, static_cast<size_t>(dec_hidden)) ||
            !read_vec(dec3_w, 2 * static_cast<size_t>(dec_hidden)) ||
            !read_vec(dec3_b, 2)) {
            err = "Truncated VASONet weights data";
            return false;
        }
        return true;
    }
};

inline void linear_relu(int rows, int cols, const double* W, const double* b, const double* x, double* y) {
#ifdef __APPLE__
    std::memcpy(y, b, static_cast<size_t>(rows) * sizeof(double));
    cblas_dgemv(CblasRowMajor, CblasNoTrans, rows, cols, 1.0, W, cols, x, 1, 1.0, y, 1);
    for (int i = 0; i < rows; ++i) {
        if (y[i] < 0.0) y[i] = 0.0;
    }
#else
    for (int i = 0; i < rows; ++i) {
        const double* wi = W + static_cast<size_t>(i) * static_cast<size_t>(cols);
        double acc = b[i];
        for (int j = 0; j < cols; ++j) {
            acc += wi[j] * x[j];
        }
        y[i] = acc > 0.0 ? acc : 0.0;
    }
#endif
}

inline void linear_plain(int rows, int cols, const double* W, const double* b, const double* x, double* y) {
#ifdef __APPLE__
    std::memcpy(y, b, static_cast<size_t>(rows) * sizeof(double));
    cblas_dgemv(CblasRowMajor, CblasNoTrans, rows, cols, 1.0, W, cols, x, 1, 1.0, y, 1);
#else
    for (int i = 0; i < rows; ++i) {
        const double* wi = W + static_cast<size_t>(i) * static_cast<size_t>(cols);
        double acc = b[i];
        for (int j = 0; j < cols; ++j) {
            acc += wi[j] * x[j];
        }
        y[i] = acc;
    }
#endif
}

inline void tri_quality_xy(const double* coords, int64_t a, int64_t b, int64_t c, double& det, double& q) {
    const double ax = coords[3 * a], ay = coords[3 * a + 1];
    const double ux = coords[3 * b] - ax, uy = coords[3 * b + 1] - ay;
    const double vx = coords[3 * c] - ax, vy = coords[3 * c + 1] - ay;
    det = ux * vy - uy * vx;
    const double wx = vx - ux, wy = vy - uy;
    const double denom = ux * ux + uy * uy + vx * vx + vy * vy + wx * wx + wy * wy;
    q = kTwoSqrt3 * det / denom;
}

struct VASONetContext {
    VASONetWeights w;
    int64_t nv = 0;
    int64_t ne = 0;
    std::vector<std::vector<int64_t>> incident;
    std::vector<std::vector<int64_t>> rings;

    // Reusable scratch buffers (zero heap allocations per smooth call / per vertex)
    std::vector<double> padded;
    std::vector<double> h_cat;
    std::vector<double> h1;
    std::vector<double> h2;
    std::vector<double> h3;
    std::vector<double> work;
    std::vector<unsigned char> is_candidate;
    std::vector<int64_t> candidates;

    void build_topology(int64_t num_v, int64_t num_e, const int64_t* tri) {
        nv = num_v;
        ne = num_e;
        incident.assign(static_cast<size_t>(nv), {});
        for (int64_t e = 0; e < ne; ++e) {
            incident[static_cast<size_t>(tri[3 * e])].push_back(e);
            incident[static_cast<size_t>(tri[3 * e + 1])].push_back(e);
            incident[static_cast<size_t>(tri[3 * e + 2])].push_back(e);
        }
        rings.assign(static_cast<size_t>(nv), {});
        for (int64_t v = 0; v < nv; ++v) {
            const auto& inc = incident[static_cast<size_t>(v)];
            if (inc.empty()) continue;
            std::map<int64_t, int64_t> links;
            for (int64_t e : inc) {
                const int64_t t0 = tri[3 * e], t1 = tri[3 * e + 1], t2 = tri[3 * e + 2];
                if (t0 == v) {
                    links[t1] = t2;
                } else if (t1 == v) {
                    links[t2] = t0;
                } else {
                    links[t0] = t1;
                }
            }
            if (links.empty()) continue;
            std::vector<int64_t> ring;
            ring.reserve(inc.size());
            int64_t current = links.begin()->first;  // min(links)
            while (true) {
                auto it = links.find(current);
                if (it == links.end()) break;
                if (std::find(ring.begin(), ring.end(), current) != ring.end()) break;
                ring.push_back(current);
                current = it->second;
            }
            if (!ring.empty() && current == ring[0] && ring.size() == inc.size()) {
                rings[static_cast<size_t>(v)] = std::move(ring);
            }
        }
        padded.assign(static_cast<size_t>(w.coord_width), 0.0);
        h_cat.assign(static_cast<size_t>(w.geo_out + w.topo_out), 0.0);
        h1.assign(static_cast<size_t>(w.dec_hidden), 0.0);
        h2.assign(static_cast<size_t>(w.dec_hidden), 0.0);
        h3.assign(static_cast<size_t>(w.dec_hidden), 0.0);
        work.resize(static_cast<size_t>(3 * nv));
        is_candidate.resize(static_cast<size_t>(nv));
    }

    void predict_normalized(const double* input_padded, int32_t valence, double out[2]) {
        const int cat_dim = w.geo_out + w.topo_out;
        linear_relu(w.geo_out, w.coord_width, w.geo_w.data(), w.geo_b.data(), input_padded, h_cat.data());
        std::memcpy(
            h_cat.data() + w.geo_out,
            w.topo_lut.data() + static_cast<size_t>(valence) * static_cast<size_t>(w.topo_out),
            static_cast<size_t>(w.topo_out) * sizeof(double));
        linear_relu(w.dec_hidden, cat_dim, w.dec0_w.data(), w.dec0_b.data(), h_cat.data(), h1.data());
        linear_relu(w.dec_hidden, w.dec_hidden, w.dec1_w.data(), w.dec1_b.data(), h1.data(), h2.data());
        linear_relu(w.dec_hidden, w.dec_hidden, w.dec2_w.data(), w.dec2_b.data(), h2.data(), h3.data());
        linear_plain(2, w.dec_hidden, w.dec3_w.data(), w.dec3_b.data(), h3.data(), out);
    }
};

void write_error(char* error, uint64_t error_size, const std::string& msg) {
    if (error && error_size > 0) {
        std::snprintf(error, static_cast<size_t>(error_size), "%s", msg.c_str());
    }
}

}  // namespace

extern "C" void* vasonet_create(
    const char* weights_path, int64_t nv, int64_t ne, const int64_t* triangles,
    char* error, uint64_t error_size) {
    write_error(error, error_size, "");
    if (!weights_path || nv <= 0 || ne <= 0 || !triangles) {
        write_error(error, error_size, "Invalid arguments to vasonet_create");
        return nullptr;
    }
    try {
        auto* ctx = new VASONetContext();
        std::string err;
        if (!ctx->w.load(weights_path, err)) {
            delete ctx;
            write_error(error, error_size, err);
            return nullptr;
        }
        ctx->build_topology(nv, ne, triangles);
        return static_cast<void*>(ctx);
    } catch (const std::exception& e) {
        write_error(error, error_size, e.what());
        return nullptr;
    } catch (...) {
        write_error(error, error_size, "Unknown exception in vasonet_create");
        return nullptr;
    }
}

extern "C" void vasonet_destroy(void* handle) {
    delete static_cast<VASONetContext*>(handle);
}

extern "C" int vasonet_predict(void* handle, const double* padded, int32_t valence, double* out2) {
    auto* ctx = static_cast<VASONetContext*>(handle);
    if (!ctx || !padded || !out2 || valence < 0 || valence > ctx->w.max_valence) {
        return 3;
    }
    ctx->predict_normalized(padded, valence, out2);
    return 0;
}

extern "C" int vasonet_smooth(
    void* handle,
    int64_t nv, double* coordinates,
    int64_t ne, const int64_t* triangles,
    const int32_t* fixed,
    double threshold, int64_t max_selected, int32_t outer_limit,
    SmoothingResult* out, char* error, uint64_t error_size) {
    if (!out || !error || !error_size) return 3;
    std::memset(out, 0, sizeof(*out));
    error[0] = 0;

    auto finish = [&](int status, const std::string& msg = "") {
        out->status = status;
        if (!msg.empty()) write_error(error, error_size, msg);
        return status;
    };

    auto* ctx = static_cast<VASONetContext*>(handle);
    if (!ctx || !coordinates || !triangles || !fixed || nv != ctx->nv || ne != ctx->ne ||
        max_selected < 0 || outer_limit < 1) {
        return finish(3, "Invalid arguments to vasonet_smooth");
    }

    // 1. Fast-path quality scan and candidate marking
    std::fill(ctx->is_candidate.begin(), ctx->is_candidate.end(), 0);
    double min_q = std::numeric_limits<double>::infinity();
    for (int64_t e = 0; e < ne; ++e) {
        const int64_t a = triangles[3 * e];
        const int64_t b = triangles[3 * e + 1];
        const int64_t c = triangles[3 * e + 2];
        double det = 0.0, q = 0.0;
        tri_quality_xy(coordinates, a, b, c, det, q);
        if (!std::isfinite(det) || !std::isfinite(q) || !(det > 0.0)) {
            return finish(3, "Non-positive Jacobian or invalid coordinates");
        }
        if (q < min_q) min_q = q;
        if (q < threshold) {
            ctx->is_candidate[static_cast<size_t>(a)] = 1;
            ctx->is_candidate[static_cast<size_t>(b)] = 1;
            ctx->is_candidate[static_cast<size_t>(c)] = 1;
        }
    }
    if (min_q >= threshold) {
        return finish(0);
    }

    ctx->candidates.clear();
    for (int64_t v = 0; v < nv && static_cast<int64_t>(ctx->candidates.size()) < max_selected; ++v) {
        if (ctx->is_candidate[static_cast<size_t>(v)] && fixed[v] == 0) {
            ctx->candidates.push_back(v);
        }
    }
    if (ctx->candidates.empty()) {
        return finish(0);
    }

    out->called = 1;
    out->selected = static_cast<int32_t>(ctx->candidates.size());

    // 2. Patch-wise VASONet inference with strict local 1-ring acceptance
    const auto opt_started = std::chrono::steady_clock::now();
    std::memcpy(ctx->work.data(), coordinates, static_cast<size_t>(3 * nv) * sizeof(double));
    double* work = ctx->work.data();

    for (int32_t outer = 0; outer < outer_limit; ++outer) {
        for (int64_t v : ctx->candidates) {
            const auto& ring = ctx->rings[static_cast<size_t>(v)];
            const int32_t valence = static_cast<int32_t>(ring.size());
            if (valence < 3 || valence > ctx->w.max_valence) continue;

            double min_x = std::numeric_limits<double>::infinity();
            double min_y = std::numeric_limits<double>::infinity();
            double max_x = -std::numeric_limits<double>::infinity();
            double max_y = -std::numeric_limits<double>::infinity();
            for (int32_t k = 0; k < valence; ++k) {
                const int64_t nb = ring[static_cast<size_t>(k)];
                const double x = work[3 * nb];
                const double y = work[3 * nb + 1];
                if (x < min_x) min_x = x;
                if (x > max_x) max_x = x;
                if (y < min_y) min_y = y;
                if (y > max_y) max_y = y;
            }
            const double scale = std::max(max_x - min_x, max_y - min_y);
            if (!(scale > 0.0)) continue;

            std::fill(ctx->padded.begin(), ctx->padded.end(), 0.0);
            const double inv_scale = 1.0 / scale;
            for (int32_t k = 0; k < valence; ++k) {
                const int64_t nb = ring[static_cast<size_t>(k)];
                ctx->padded[static_cast<size_t>(2 * k)] = (work[3 * nb] - min_x) * inv_scale;
                ctx->padded[static_cast<size_t>(2 * k + 1)] = (work[3 * nb + 1] - min_y) * inv_scale;
            }

            double pred[2] = {};
            ctx->predict_normalized(ctx->padded.data(), valence, pred);
            const double prop_x = pred[0] * scale + min_x;
            const double prop_y = pred[1] * scale + min_y;
            if (!std::isfinite(prop_x) || !std::isfinite(prop_y)) continue;

            const auto& inc = ctx->incident[static_cast<size_t>(v)];
            double before = std::numeric_limits<double>::infinity();
            for (int64_t e : inc) {
                double det = 0.0, q = 0.0;
                tri_quality_xy(work, triangles[3 * e], triangles[3 * e + 1], triangles[3 * e + 2], det, q);
                if (q < before) before = q;
            }

            const double orig_x = work[3 * v];
            const double orig_y = work[3 * v + 1];
            work[3 * v] = prop_x;
            work[3 * v + 1] = prop_y;

            bool valid = true;
            double after = std::numeric_limits<double>::infinity();
            for (int64_t e : inc) {
                double det = 0.0, q = 0.0;
                tri_quality_xy(work, triangles[3 * e], triangles[3 * e + 1], triangles[3 * e + 2], det, q);
                if (!std::isfinite(det) || !std::isfinite(q) || !(det > 0.0)) {
                    valid = false;
                    break;
                }
                if (q < after) after = q;
            }

            if (valid && after > before) {
                ++out->moved;
            } else {
                work[3 * v] = orig_x;
                work[3 * v + 1] = orig_y;
            }
        }
    }
    out->seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - opt_started).count();

    if (out->moved > 0) {
        for (int64_t e = 0; e < ne; ++e) {
            double det = 0.0, q = 0.0;
            tri_quality_xy(work, triangles[3 * e], triangles[3 * e + 1], triangles[3 * e + 2], det, q);
            if (!std::isfinite(det) || !std::isfinite(q) || !(det > 0.0)) {
                out->moved = 0;
                return finish(2, "Post-smoothing validation failed");
            }
        }
        std::memcpy(coordinates, work, static_cast<size_t>(3 * nv) * sizeof(double));
        return finish(1);
    }

    return finish(0);
}
