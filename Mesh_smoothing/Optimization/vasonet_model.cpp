// Part 3: Pure C++ FP64 VASONet model inference on 1-ring patches.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace {

struct VASONetWeights {
    int32_t coord_width = 0;
    int32_t geo_out = 0;
    int32_t topo_out = 0;
    int32_t dec_hidden = 0;
    int32_t max_valence = 0;

    std::vector<double> geo_w, geo_b, topo_lut;
    std::vector<double> dec0_w, dec0_b, dec1_w, dec1_b, dec2_w, dec2_b, dec3_w, dec3_b;

    bool load(const std::string& path, std::string& err) {
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            err = "Cannot open VASONet weights file: " + path;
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

inline void linear_relu(int rows, int cols, const double* W, const double* b,
                        const double* x, double* y) {
    for (int i = 0; i < rows; ++i) {
        const double* wi = W + static_cast<size_t>(i) * static_cast<size_t>(cols);
        double acc = b[i];
        for (int j = 0; j < cols; ++j) acc += wi[j] * x[j];
        y[i] = acc > 0.0 ? acc : 0.0;
    }
}

inline void linear_plain(int rows, int cols, const double* W, const double* b,
                         const double* x, double* y) {
    for (int i = 0; i < rows; ++i) {
        const double* wi = W + static_cast<size_t>(i) * static_cast<size_t>(cols);
        double acc = b[i];
        for (int j = 0; j < cols; ++j) acc += wi[j] * x[j];
        y[i] = acc;
    }
}

inline bool positive_xy(double px, double py, double ax, double ay, double bx, double by) {
    const double det = (ax - px) * (by - py) - (ay - py) * (bx - px);
    return std::isfinite(det) && det > 0.0;
}

size_t count_inverted_ring(double px, double py, const double* x, const std::vector<int64_t>& ring) {
    const size_t n = ring.size();
    size_t inv = 0;
    for (size_t k = 0; k < n; ++k) {
        const int64_t a = ring[k];
        const int64_t b = ring[(k + 1) % n];
        if (!positive_xy(px, py, x[3 * a], x[3 * a + 1], x[3 * b], x[3 * b + 1])) ++inv;
    }
    return inv;
}

std::vector<int64_t> build_closed_ring(int64_t v, const int64_t* tri,
                                       const std::vector<int64_t>& inc) {
    if (inc.size() < 3) return {};
    std::map<int64_t, int64_t> links;
    for (int64_t e : inc) {
        const int64_t t0 = tri[3 * e], t1 = tri[3 * e + 1], t2 = tri[3 * e + 2];
        if (t0 == v) links[t1] = t2;
        else if (t1 == v) links[t2] = t0;
        else links[t0] = t1;
    }
    if (links.size() != inc.size()) return {};
    std::vector<int64_t> ring;
    ring.reserve(inc.size());
    int64_t start = links.begin()->first;
    int64_t cur = start;
    while (true) {
        auto it = links.find(cur);
        if (it == links.end()) return {};
        ring.push_back(cur);
        cur = it->second;
        links.erase(it);
        if (cur == start) break;
    }
    return links.empty() ? ring : std::vector<int64_t>{};
}

}  // namespace

int run_vasonet_model(const char* weights_path, int64_t nv, double* x, int64_t ne,
                      const int64_t* tri, const unsigned char* is_free,
                      int32_t outer_limit, std::string& err_msg) {
    if (!weights_path || weights_path[0] == '\0') {
        err_msg = "VASONet requires a valid weights_path";
        return 3;
    }

    static std::map<std::string, VASONetWeights> weight_cache;
    const std::string key(weights_path);
    auto it = weight_cache.find(key);
    if (it == weight_cache.end()) {
        VASONetWeights loaded;
        if (!loaded.load(key, err_msg)) return 4;
        it = weight_cache.emplace(key, std::move(loaded)).first;
    }
    const VASONetWeights& w = it->second;

    // Build 1-ring incident triangles only for free vertices
    std::vector<std::vector<int64_t>> incident(static_cast<size_t>(nv));
    for (int64_t e = 0; e < ne; ++e) {
        const int64_t a = tri[3 * e], b = tri[3 * e + 1], c = tri[3 * e + 2];
        if (is_free[static_cast<size_t>(a)]) incident[static_cast<size_t>(a)].push_back(e);
        if (is_free[static_cast<size_t>(b)]) incident[static_cast<size_t>(b)].push_back(e);
        if (is_free[static_cast<size_t>(c)]) incident[static_cast<size_t>(c)].push_back(e);
    }

    std::vector<std::pair<int64_t, std::vector<int64_t>>> active;
    for (int64_t v = 0; v < nv; ++v) {
        if (!is_free[static_cast<size_t>(v)]) continue;
        auto ring = build_closed_ring(v, tri, incident[static_cast<size_t>(v)]);
        const int32_t val = static_cast<int32_t>(ring.size());
        if (val >= 3 && val <= w.max_valence && 2 * val <= w.coord_width) {
            active.emplace_back(v, std::move(ring));
        }
    }
    if (active.empty()) return 0;

    const int cat_dim = w.geo_out + w.topo_out;
    std::vector<double> padded(static_cast<size_t>(w.coord_width), 0.0);
    std::vector<double> h_cat(static_cast<size_t>(cat_dim), 0.0);
    std::vector<double> h1(static_cast<size_t>(w.dec_hidden), 0.0);
    std::vector<double> h2(static_cast<size_t>(w.dec_hidden), 0.0);
    std::vector<double> h3(static_cast<size_t>(w.dec_hidden), 0.0);

    for (int32_t outer = 0; outer < outer_limit; ++outer) {
        bool moved = false;
        for (const auto& item : active) {
            const int64_t v = item.first;
            const std::vector<int64_t>& ring = item.second;
            const int32_t valence = static_cast<int32_t>(ring.size());

            double min_x = std::numeric_limits<double>::infinity();
            double min_y = std::numeric_limits<double>::infinity();
            double max_x = -std::numeric_limits<double>::infinity();
            double max_y = -std::numeric_limits<double>::infinity();
            for (int32_t k = 0; k < valence; ++k) {
                const int64_t nb = ring[static_cast<size_t>(k)];
                const double nx = x[3 * nb], ny = x[3 * nb + 1];
                if (nx < min_x) min_x = nx;
                if (nx > max_x) max_x = nx;
                if (ny < min_y) min_y = ny;
                if (ny > max_y) max_y = ny;
            }
            const double scale = std::max(max_x - min_x, max_y - min_y);
            if (!std::isfinite(scale) || !(scale > 0.0)) continue;

            std::fill(padded.begin(), padded.end(), 0.0);
            const double inv_scale = 1.0 / scale;
            for (int32_t k = 0; k < valence; ++k) {
                const int64_t nb = ring[static_cast<size_t>(k)];
                padded[static_cast<size_t>(2 * k)] = (x[3 * nb] - min_x) * inv_scale;
                padded[static_cast<size_t>(2 * k + 1)] = (x[3 * nb + 1] - min_y) * inv_scale;
            }

            linear_relu(w.geo_out, w.coord_width, w.geo_w.data(), w.geo_b.data(),
                        padded.data(), h_cat.data());
            std::memcpy(
                h_cat.data() + w.geo_out,
                w.topo_lut.data() + static_cast<size_t>(valence) * static_cast<size_t>(w.topo_out),
                static_cast<size_t>(w.topo_out) * sizeof(double));
            linear_relu(w.dec_hidden, cat_dim, w.dec0_w.data(), w.dec0_b.data(), h_cat.data(), h1.data());
            linear_relu(w.dec_hidden, w.dec_hidden, w.dec1_w.data(), w.dec1_b.data(), h1.data(), h2.data());
            linear_relu(w.dec_hidden, w.dec_hidden, w.dec2_w.data(), w.dec2_b.data(), h2.data(), h3.data());

            double pred[2] = {};
            linear_plain(2, w.dec_hidden, w.dec3_w.data(), w.dec3_b.data(), h3.data(), pred);

            const double prop_x = pred[0] * scale + min_x;
            const double prop_y = pred[1] * scale + min_y;
            if (!std::isfinite(prop_x) || !std::isfinite(prop_y)) continue;

            const size_t before_inv = count_inverted_ring(x[3 * v], x[3 * v + 1], x, ring);
            const size_t after_inv = count_inverted_ring(prop_x, prop_y, x, ring);
            if (after_inv <= before_inv) {
                if (prop_x != x[3 * v] || prop_y != x[3 * v + 1]) {
                    x[3 * v] = prop_x;
                    x[3 * v + 1] = prop_y;
                    moved = true;
                }
            }
        }
        if (!moved) break;
    }
    return 0;
}
