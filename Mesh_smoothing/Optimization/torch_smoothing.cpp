// LibTorch DualMLP model and GS/Jacobi update rules for normalized 2D ring centers.
#include <torch/extension.h>
#include <torch/script.h>
#include <torch/torch.h>

#include "quad_quality.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr double kTwoSqrt3 = 3.4641016151377544;
constexpr int kJacobiStepAttempts = 10;

class DualMLP final : public torch::nn::Module {
    torch::nn::Sequential geo_mlp{nullptr};
    torch::nn::Sequential topo_mlp{nullptr};
    torch::nn::Sequential decoder{nullptr};
    std::vector<torch::Tensor> topology;

public:
    const int64_t max_valence;
    const torch::Device device;
    const torch::ScalarType dtype;

    DualMLP(const pybind11::dict& weights, const std::string& device_name, bool fp32)
        : max_valence(weights["geo_mlp.0.weight"].cast<torch::Tensor>().size(1) / 2),
          device(device_name),
          dtype(fp32 ? torch::kFloat32 : torch::kFloat64) {
        torch::NoGradGuard no_grad;
        geo_mlp = register_module("geo_mlp", torch::nn::Sequential(
            torch::nn::Linear(2 * max_valence, 320), torch::nn::ReLU(), torch::nn::Dropout(0.0064)));
        topo_mlp = register_module("topo_mlp", torch::nn::Sequential(
            torch::nn::Linear(1, 32), torch::nn::ReLU(),
            torch::nn::Linear(32, 32), torch::nn::ReLU(),
            torch::nn::Linear(32, 32), torch::nn::ReLU(),
            torch::nn::Linear(32, 32), torch::nn::ReLU()));
        decoder = register_module("decoder", torch::nn::Sequential(
            torch::nn::Linear(352, 512), torch::nn::ReLU(), torch::nn::Dropout(0.0330),
            torch::nn::Linear(512, 512), torch::nn::ReLU(), torch::nn::Dropout(0.0330),
            torch::nn::Linear(512, 512), torch::nn::ReLU(), torch::nn::Dropout(0.0330),
            torch::nn::Linear(512, 2)));

        for (auto& param : named_parameters())
            param.value().copy_(weights[pybind11::str(param.key())].cast<torch::Tensor>());
        eval();
        to(device, dtype);

        // Single-node CPU predictions reuse the embedding for each possible degree.
        if (device.is_cpu()) {
            for (int64_t v = 0; v <= max_valence; ++v)
                topology.push_back(topo_mlp->forward(torch::full({1, 1}, double(v), dtype)));
        }
    }

    torch::Tensor forward(const torch::Tensor& rings, const torch::Tensor& degrees) {
        auto ht = device.is_cpu() && degrees.numel() == 1
            ? topology.at(degrees.item<int64_t>())
            : topo_mlp->forward(degrees.to(dtype).reshape({-1, 1}));
        auto hg = geo_mlp->forward(rings.flatten(1));
        return decoder->forward(torch::cat({hg, ht}, 1));
    }
};

inline torch::Tensor cross2d(const torch::Tensor& a, const torch::Tensor& b) {
    return a.select(-1, 0) * b.select(-1, 1) - a.select(-1, 1) * b.select(-1, 0);
}

std::pair<torch::Tensor, torch::Tensor> triangle_quality(
    const torch::Tensor& xy, const torch::Tensor& triangles) {
    auto points = xy.index({triangles});
    auto first = points.select(1, 1) - points.select(1, 0);
    auto second = points.select(1, 2) - points.select(1, 0);
    auto det = cross2d(first, second);
    auto length2 = (first.square() + second.square() + (first - second).square()).sum(-1);
    auto quality = torch::where(length2 > 0.0, kTwoSqrt3 * det / length2, -1.0);
    quality = quality.masked_fill(~(torch::isfinite(det) & torch::isfinite(length2) & torch::isfinite(quality)),
                                  std::numeric_limits<double>::quiet_NaN());
    return {det, quality};
}

inline bool ring_stats(double cx, double cy,
                       const std::vector<double>& rx, const std::vector<double>& ry,
                       int64_t val, int& inv, double& q_min) {
    inv = 0;
    q_min = std::numeric_limits<double>::infinity();
    for (int64_t k = 0; k < val; ++k) {
        const size_t ks = static_cast<size_t>(k);
        const size_t kn = static_cast<size_t>((k + 1 == val) ? 0 : (k + 1));
        const double ux = rx[ks] - cx, uy = ry[ks] - cy;
        const double vx = rx[kn] - cx, vy = ry[kn] - cy;
        const double ex = ux - vx,     ey = uy - vy;
        const double det = ux * vy - uy * vx;
        const double denom = (ux * ux + vx * vx + ex * ex) + (uy * uy + vy * vy + ey * ey);
        const double q = (denom > 0.0) ? (kTwoSqrt3 * det / denom) : -1.0;
        if (!std::isfinite(det) || !std::isfinite(denom) || !std::isfinite(q)) return false;
        if (det <= 0.0) ++inv;
        if (q < q_min) q_min = q;
    }
    return true;
}

inline bool accept_ring_move(double cur_x, double cur_y, double px, double py,
                             const std::vector<double>& rx, const std::vector<double>& ry,
                             int64_t val) {
    if (!std::isfinite(px) || !std::isfinite(py)) return false;
    int before_inv = 0, after_inv = 0;
    double before_q = 0.0, after_q = 0.0;
    return ring_stats(cur_x, cur_y, rx, ry, val, before_inv, before_q) &&
           ring_stats(px, py, rx, ry, val, after_inv, after_q) &&
           after_inv <= before_inv && after_q >= before_q;
}

inline bool quad_ring_stats(double cx, double cy, const std::vector<double>& rx,
                            const std::vector<double>& ry, int64_t count, int& inv, double& q_min) {
    inv = 0;
    q_min = std::numeric_limits<double>::infinity();
    for (int64_t k = 0; k < count; k += 2) {
        const int64_t next = (k + 2) % count;
        const double xy[4][2] = {{cx, cy}, {rx[k], ry[k]}, {rx[k + 1], ry[k + 1]}, {rx[next], ry[next]}};
        const double* points[4] = {xy[0], xy[1], xy[2], xy[3]};
        double det, q;
        if (!quad_quality_xy(points, det, q)) return false;
        if (det <= 0.0) ++inv;
        q_min = std::min(q_min, q);
    }
    return true;
}

template <typename scalar_t>
void gauss_seidel_loop(DualMLP& model, const torch::Tensor& degrees,
                       double* c_ptr, int64_t stride,
                       const int64_t* centers_ptr, const int64_t* rings_ptr,
                       int64_t m, int64_t outer) {
    const auto* val_ptr = degrees.data_ptr<int64_t>();
    const auto max_valence = model.max_valence;
    auto in_t = torch::zeros({1, max_valence, 2},
                             torch::TensorOptions().dtype(model.dtype).device(torch::kCPU));
    scalar_t* dst = in_t.data_ptr<scalar_t>();
    std::vector<double> rx(static_cast<size_t>(max_valence));
    std::vector<double> ry(static_cast<size_t>(max_valence));

    for (int64_t it = 0; it < outer; ++it) {
        bool moved = false;
        for (int64_t idx = 0; idx < m; ++idx) {
            const int64_t v = centers_ptr[idx];
            const int64_t val = val_ptr[idx];
            const int64_t* ring = rings_ptr + idx * max_valence;

            double min_x = c_ptr[stride * ring[0]], max_x = min_x;
            double min_y = c_ptr[stride * ring[0] + 1], max_y = min_y;
            bool finite_ring = true;
            for (int64_t k = 0; k < val; ++k) {
                const double xk = c_ptr[stride * ring[k]];
                const double yk = c_ptr[stride * ring[k] + 1];
                if (!std::isfinite(xk) || !std::isfinite(yk)) {
                    finite_ring = false;
                    break;
                }
                rx[static_cast<size_t>(k)] = xk;
                ry[static_cast<size_t>(k)] = yk;
                min_x = std::min(min_x, xk); max_x = std::max(max_x, xk);
                min_y = std::min(min_y, yk); max_y = std::max(max_y, yk);
            }
            const double scale = std::max(max_x - min_x, max_y - min_y);
            if (!finite_ring || !std::isfinite(scale) || scale <= 0.0) continue;

            for (int64_t k = 0; k < val; ++k) {
                dst[2 * k]     = static_cast<scalar_t>((rx[static_cast<size_t>(k)] - min_x) / scale);
                dst[2 * k + 1] = static_cast<scalar_t>((ry[static_cast<size_t>(k)] - min_y) / scale);
            }
            std::fill(dst + 2 * val, dst + 2 * max_valence, scalar_t(0));

            auto out_t = model.forward(in_t, degrees.narrow(0, idx, 1)).contiguous();
            const scalar_t* op = out_t.template data_ptr<scalar_t>();
            const double px = static_cast<double>(op[0]) * scale + min_x;
            const double py = static_cast<double>(op[1]) * scale + min_y;
            if (!std::isfinite(px) || !std::isfinite(py)) continue;

            const double cur_x = c_ptr[stride * v];
            const double cur_y = c_ptr[stride * v + 1];
            if (accept_ring_move(cur_x, cur_y, px, py, rx, ry, val) && (px != cur_x || py != cur_y)) {
                c_ptr[stride * v]     = px;
                c_ptr[stride * v + 1] = py;
                moved = true;
            }
        }
        if (!moved) break;
    }
}

void run_jacobi(DualMLP& model, torch::Tensor coords,
                torch::Tensor centers_cpu,
                torch::Tensor rings_cpu,
                torch::Tensor valences_cpu,
                torch::Tensor triangles_cpu,
                int64_t outer) {
    torch::NoGradGuard no_grad;
    auto xy_slice = coords.slice(1, 0, 2);
    auto xy = xy_slice.contiguous().to(model.device);
    auto centers = centers_cpu.to(model.device, torch::kInt64);
    auto rings = rings_cpu.to(model.device, torch::kInt64);
    auto val_i64 = valences_cpu.to(model.device, torch::kInt64);
    auto valid = torch::arange(model.max_valence, torch::TensorOptions().dtype(torch::kInt64).device(model.device))
                     .unsqueeze(0) < val_i64.unsqueeze(1);
    auto triangles = triangles_cpu.to(model.device, torch::kInt64);
    auto moving_vertices = torch::zeros({xy.size(0)}, xy.options().dtype(torch::kBool));

    for (int64_t it = 0; it < outer; ++it) {
        auto ring_xy = xy.index({rings});
        auto lower = ring_xy.amin({1});
        auto scale = (ring_xy.amax({1}) - lower).amax({-1});
        auto ok_scale = torch::isfinite(scale) & (scale > 0.0);
        auto inv_scale = torch::where(ok_scale, 1.0 / scale.clamp_min(1e-300), 0.0);
        auto norm_ring = torch::where(
            valid.unsqueeze(-1),
            (ring_xy - lower.unsqueeze(1)) * inv_scale.unsqueeze(-1).unsqueeze(-1),
            0.0);

        auto pred = model.forward(norm_ring.to(model.dtype), val_i64).to(torch::kFloat64);
        auto prop = pred * scale.unsqueeze(-1) + lower;
        auto cur_c = xy.index({centers});
        // Padding repeats the first neighbor, so rolling also closes short rings.
        auto next_xy = ring_xy.roll({-1}, {1});

        auto ring_quality = [&](const torch::Tensor& center) {
            auto u = ring_xy - center.unsqueeze(1);
            auto v = next_xy - center.unsqueeze(1);
            auto det = cross2d(u, v);
            auto denom = (u.square() + v.square() + (u - v).square()).sum(-1);
            auto q = torch::where(denom > 0.0, kTwoSqrt3 * det / denom, -1.0);
            auto ok = (torch::isfinite(det) & torch::isfinite(denom) & torch::isfinite(q))
                          .masked_fill(~valid, true).all(-1);
            auto inv = (det <= 0.0).masked_fill(~valid, false).sum({1});
            auto q_min = q.masked_fill(~valid, std::numeric_limits<double>::infinity()).amin({1});
            return std::tuple{ok, inv, q_min};
        };
        const auto [before_ok, before_inv, before_ring_min] = ring_quality(cur_c);
        const auto [after_ok, after_inv, after_ring_min] = ring_quality(prop);
        auto accept = ok_scale & torch::isfinite(prop).all(-1) & before_ok & after_ok &
                      (after_inv <= before_inv) & (after_ring_min >= before_ring_min);
        auto delta = torch::where(accept.unsqueeze(-1), prop, cur_c) - cur_c;
        auto moving = (delta != 0.0).any(-1);
        if (!moving.any().item<bool>()) break;

        // Compare the same incident triangles before and after each joint trial step.
        moving_vertices.index_put_({centers}, moving);
        auto affected = triangles.index({moving_vertices.index({triangles}).any(-1)});
        if (affected.numel() == 0) {
            xy.index_put_({centers}, cur_c + delta);
            continue;
        }
        const auto [before_det, before_q] = triangle_quality(xy, affected);
        if (!torch::isfinite(before_q).all().item<bool>()) break;
        auto before_min = before_q.min();
        auto was_positive = before_det > 0.0;

        bool committed = false;
        double step = 1.0;
        for (int attempt = 0; attempt < kJacobiStepAttempts; ++attempt) {
            xy.index_put_({centers}, cur_c + step * delta);
            const auto [after_det, after_q] = triangle_quality(xy, affected);
            if ((torch::isfinite(after_q) & (~was_positive | (after_det > 0.0)) & (after_q >= before_min))
                    .all().item<bool>()) {
                committed = true;
                break;
            }
            step *= 0.5;
        }
        if (!committed) {
            xy.index_put_({centers}, cur_c);
            break;
        }
    }
    xy_slice.copy_(xy.to(torch::kCPU));
}

void run_gauss_seidel_cpu(DualMLP& model, torch::Tensor coords,
                          torch::Tensor centers_cpu,
                          torch::Tensor rings_cpu,
                          torch::Tensor valences_cpu,
                          int64_t outer) {
    torch::NoGradGuard no_grad;
    TORCH_CHECK(model.device.is_cpu(), "Gauss-Seidel requires CPU device");
    AT_DISPATCH_FLOATING_TYPES(model.dtype, "gauss_seidel_cpu", [&] {
        gauss_seidel_loop<scalar_t>(
            model, valences_cpu, coords.data_ptr<double>(), coords.size(1),
            centers_cpu.data_ptr<int64_t>(), rings_cpu.data_ptr<int64_t>(),
            centers_cpu.size(0), outer);
    });
}

class ScriptModel {
    torch::jit::script::Module module;
    std::unordered_map<int64_t, torch::Tensor> adj_cache;

public:
    const torch::Device device;
    const torch::ScalarType dtype;
    const int64_t max_valence;

    ScriptModel(const std::string& path, const std::string& device_name, bool fp32, int64_t max_val)
        : module(torch::jit::load(path, torch::Device(device_name))),
          device(device_name),
          dtype(fp32 ? torch::kFloat32 : torch::kFloat64),
          max_valence(max_val) {
        module.eval();
        module.to(device, dtype);
    }

    const torch::Tensor& ring_adj(int64_t n) {
        auto it = adj_cache.find(n);
        if (it != adj_cache.end()) return it->second;
        auto adj = torch::zeros({1, n + 1, n + 1},
                                torch::TensorOptions().dtype(torch::kBool).device(torch::kCPU));
        auto acc = adj.accessor<bool, 3>();
        for (int64_t k = 0; k < n; ++k) {
            acc[0][0][1 + k] = true;
            acc[0][1 + k][0] = true;
            acc[0][1 + k][1 + ((k + 1) % n)] = true;
            acc[0][1 + k][1 + ((k - 1 + n) % n)] = true;
        }
        return adj_cache.emplace(n, adj.to(device)).first->second;
    }

    torch::Tensor forward(const torch::Tensor& ring) {
        return forward_batched(ring, ring_adj(ring.size(1)));
    }

    torch::Tensor forward_batched(const torch::Tensor& ring, const torch::Tensor& adj) {
        std::vector<torch::jit::IValue> inputs;
        inputs.reserve(2);
        inputs.push_back(ring);
        inputs.push_back(adj);
        return module.forward(inputs).toTensor();
    }
};

std::pair<double, double> triangle_quality(const double* coords, int64_t stride,
                                           const int64_t* vertices) {
    const double* a = coords + stride * vertices[0];
    const double* b = coords + stride * vertices[1];
    const double* c = coords + stride * vertices[2];
    const double ux = b[0] - a[0], uy = b[1] - a[1];
    const double vx = c[0] - a[0], vy = c[1] - a[1];
    const double ex = ux - vx, ey = uy - vy;
    const double det = ux * vy - uy * vx;
    const double length2 = (ux * ux + vx * vx + ex * ex) + (uy * uy + vy * vy + ey * ey);
    const double quality = length2 > 0.0 ? kTwoSqrt3 * det / length2 : -1.0;
    if (!std::isfinite(det) || !std::isfinite(length2) || !std::isfinite(quality)) {
        return {det, std::numeric_limits<double>::quiet_NaN()};
    }
    return {det, quality};
}

template <int width>
std::pair<double, double> element_quality(const double* coords, int64_t stride, const int64_t* vertices) {
    if constexpr (width == 3) {
        return triangle_quality(coords, stride, vertices);
    } else {
        const double* points[4] = {coords + stride * vertices[0], coords + stride * vertices[1],
                                   coords + stride * vertices[2], coords + stride * vertices[3]};
        double det, quality;
        if (!quad_quality_xy(points, det, quality)) return {det, std::numeric_limits<double>::quiet_NaN()};
        return {det, quality};
    }
}

template <typename scalar_t>
void script_gauss_seidel_loop(ScriptModel& model,
                              double* c_ptr, int64_t stride,
                              const int64_t* centers_ptr,
                              const int64_t* offsets_ptr,
                              const int64_t* indices_ptr,
                              int64_t m, int64_t outer) {
    std::unordered_map<int64_t, torch::Tensor> buf_cache;
    std::vector<double> rx, ry;

    for (int64_t it = 0; it < outer; ++it) {
        bool moved = false;
        for (int64_t idx = 0; idx < m; ++idx) {
            const int64_t v = centers_ptr[idx];
            const int64_t start = offsets_ptr[idx];
            const int64_t val = offsets_ptr[idx + 1] - start;
            if (val < 3 || (model.max_valence > 0 && val > model.max_valence)) continue;

            const double cur_x = c_ptr[stride * v];
            const double cur_y = c_ptr[stride * v + 1];
            if (!std::isfinite(cur_x) || !std::isfinite(cur_y)) continue;

            rx.resize(static_cast<size_t>(val));
            ry.resize(static_cast<size_t>(val));
            auto& in_t = buf_cache[val];
            if (!in_t.defined()) {
                in_t = torch::empty({1, val, 2},
                                    torch::TensorOptions().dtype(model.dtype).device(torch::kCPU));
            }
            scalar_t* dst = in_t.data_ptr<scalar_t>();
            bool finite_ring = true;
            for (int64_t k = 0; k < val; ++k) {
                const int64_t nb = indices_ptr[start + k];
                const double xk = c_ptr[stride * nb];
                const double yk = c_ptr[stride * nb + 1];
                if (!std::isfinite(xk) || !std::isfinite(yk)) {
                    finite_ring = false;
                    break;
                }
                rx[static_cast<size_t>(k)] = xk;
                ry[static_cast<size_t>(k)] = yk;
                dst[2 * k]     = static_cast<scalar_t>(xk - cur_x);
                dst[2 * k + 1] = static_cast<scalar_t>(yk - cur_y);
            }
            if (!finite_ring) continue;

            auto out_t = model.forward(in_t).contiguous();
            const scalar_t* op = out_t.template data_ptr<scalar_t>();
            const double px = cur_x + static_cast<double>(op[0]);
            const double py = cur_y + static_cast<double>(op[1]);

            if (accept_ring_move(cur_x, cur_y, px, py, rx, ry, val) && (px != cur_x || py != cur_y)) {
                c_ptr[stride * v]     = px;
                c_ptr[stride * v + 1] = py;
                moved = true;
            }
        }
        if (!moved) break;
    }
}

void run_script_gauss_seidel_cpu(ScriptModel& model, torch::Tensor coords,
                                 torch::Tensor centers_cpu,
                                 torch::Tensor offsets_cpu,
                                 torch::Tensor indices_cpu,
                                 int64_t outer) {
    torch::NoGradGuard no_grad;
    TORCH_CHECK(model.device.is_cpu(), "Gauss-Seidel requires CPU device");
    AT_DISPATCH_FLOATING_TYPES(model.dtype, "script_gauss_seidel_cpu", [&] {
        script_gauss_seidel_loop<scalar_t>(
            model, coords.data_ptr<double>(), coords.size(1),
            centers_cpu.data_ptr<int64_t>(),
            offsets_cpu.data_ptr<int64_t>(),
            indices_cpu.data_ptr<int64_t>(),
            centers_cpu.size(0), outer);
    });
}

template <typename scalar_t, int width>
void script_jacobi_loop(ScriptModel& model,
                        double* c_ptr, int64_t stride, int64_t nv,
                        const int64_t* centers_ptr,
                        const int64_t* offsets_ptr,
                        const int64_t* indices_ptr,
                        const int64_t* elements_ptr,
                        int64_t m, int64_t element_count,
                        int64_t outer) {
    struct ValenceGroup {
        int64_t val = 0;
        std::vector<int64_t> local_idx;
        torch::Tensor ring_buf;
        torch::Tensor adj;
    };

    std::unordered_map<int64_t, size_t> group_map;
    std::vector<ValenceGroup> groups;
    constexpr int ring_step = width == 4 ? 2 : 1;
    for (int64_t idx = 0; idx < m; ++idx) {
        const int64_t ring_size = offsets_ptr[idx + 1] - offsets_ptr[idx];
        const int64_t val = ring_size / ring_step;
        if (ring_size % ring_step != 0 || val < 3 || (model.max_valence > 0 && val > model.max_valence)) continue;
        auto [it, inserted] = group_map.emplace(val, groups.size());
        if (inserted) {
            groups.push_back(ValenceGroup{val, {}, {}, {}});
        }
        groups[it->second].local_idx.push_back(idx);
    }
    for (auto& grp : groups) {
        const int64_t batch = static_cast<int64_t>(grp.local_idx.size());
        grp.ring_buf = torch::empty(
            {batch, grp.val, 2},
            torch::TensorOptions().dtype(model.dtype).device(torch::kCPU));
        grp.adj = model.ring_adj(grp.val).expand({batch, grp.val + 1, grp.val + 1}).contiguous();
    }

    std::vector<double> base_x(static_cast<size_t>(m));
    std::vector<double> base_y(static_cast<size_t>(m));
    std::vector<double> delta_x(static_cast<size_t>(m));
    std::vector<double> delta_y(static_cast<size_t>(m));
    std::vector<uint8_t> moving_vertices(static_cast<size_t>(nv), 0);
    std::vector<int64_t> moving_indices;
    std::vector<std::pair<const int64_t*, bool>> affected;
    std::vector<double> rx, ry;

    for (int64_t it = 0; it < outer; ++it) {
        for (int64_t idx = 0; idx < m; ++idx) {
            const int64_t v = centers_ptr[idx];
            base_x[static_cast<size_t>(idx)] = c_ptr[stride * v];
            base_y[static_cast<size_t>(idx)] = c_ptr[stride * v + 1];
            moving_vertices[static_cast<size_t>(v)] = 0;
        }
        moving_indices.clear();

        for (auto& grp : groups) {
            const int64_t batch = static_cast<int64_t>(grp.local_idx.size());
            scalar_t* dst = grp.ring_buf.template data_ptr<scalar_t>();
            for (int64_t b = 0; b < batch; ++b) {
                const int64_t idx = grp.local_idx[static_cast<size_t>(b)];
                const double cur_x = base_x[static_cast<size_t>(idx)];
                const double cur_y = base_y[static_cast<size_t>(idx)];
                const int64_t start = offsets_ptr[idx];
                scalar_t* row = dst + b * grp.val * 2;
                for (int64_t k = 0; k < grp.val; ++k) {
                    const int64_t nb = indices_ptr[start + ring_step * k];
                    row[2 * k]     = static_cast<scalar_t>(c_ptr[stride * nb] - cur_x);
                    row[2 * k + 1] = static_cast<scalar_t>(c_ptr[stride * nb + 1] - cur_y);
                }
            }

            auto ring_in = model.device.is_cpu() ? grp.ring_buf : grp.ring_buf.to(model.device);
            auto out_t = model.forward_batched(ring_in, grp.adj).to(torch::kCPU).contiguous();
            const scalar_t* op = out_t.template data_ptr<scalar_t>();
            const int64_t ring_size = ring_step * grp.val;
            rx.resize(static_cast<size_t>(ring_size));
            ry.resize(static_cast<size_t>(ring_size));

            for (int64_t b = 0; b < batch; ++b) {
                const int64_t idx = grp.local_idx[static_cast<size_t>(b)];
                const double cur_x = base_x[static_cast<size_t>(idx)];
                const double cur_y = base_y[static_cast<size_t>(idx)];
                const double px = cur_x + static_cast<double>(op[2 * b]);
                const double py = cur_y + static_cast<double>(op[2 * b + 1]);
                const int64_t start = offsets_ptr[idx];
                // The model sees edge neighbors; the quad quality check also needs opposite corners.
                for (int64_t k = 0; k < ring_size; ++k) {
                    const int64_t nb = indices_ptr[start + k];
                    rx[static_cast<size_t>(k)] = c_ptr[stride * nb];
                    ry[static_cast<size_t>(k)] = c_ptr[stride * nb + 1];
                }

                bool accepted;
                if constexpr (width == 4) {
                    int before_inv, after_inv;
                    double before_q, after_q;
                    accepted = std::isfinite(px) && std::isfinite(py) &&
                               quad_ring_stats(cur_x, cur_y, rx, ry, ring_size, before_inv, before_q) &&
                               quad_ring_stats(px, py, rx, ry, ring_size, after_inv, after_q) &&
                               after_inv <= before_inv && after_q >= before_q;
                } else {
                    accepted = accept_ring_move(cur_x, cur_y, px, py, rx, ry, grp.val);
                }
                if (accepted) {
                    const double dx = px - cur_x;
                    const double dy = py - cur_y;
                    if (dx != 0.0 || dy != 0.0) {
                        delta_x[static_cast<size_t>(idx)] = dx;
                        delta_y[static_cast<size_t>(idx)] = dy;
                        moving_vertices[static_cast<size_t>(centers_ptr[idx])] = 1;
                        moving_indices.push_back(idx);
                    }
                }
            }
        }
        if (moving_indices.empty()) break;

        // Freeze the affected elements and their minimum quality before trying any step.
        affected.clear();
        double before_min = std::numeric_limits<double>::infinity();
        for (int64_t t = 0; t < element_count; ++t) {
            const auto* vertices = elements_ptr + width * t;
            if (std::none_of(vertices, vertices + width, [&](int64_t v) { return moving_vertices[v] != 0; })) {
                continue;
            }
            const auto [det, quality] = element_quality<width>(c_ptr, stride, vertices);
            if (!std::isfinite(quality)) {
                before_min = quality;
                break;
            }
            before_min = std::min(before_min, quality);
            affected.emplace_back(vertices, det > 0.0);
        }
        if (std::isnan(before_min)) break;

        bool committed = false;
        double step = 1.0;
        for (int attempt = 0; attempt < kJacobiStepAttempts; ++attempt) {
            for (int64_t idx : moving_indices) {
                const int64_t v = centers_ptr[idx];
                c_ptr[stride * v]     = base_x[static_cast<size_t>(idx)] + step * delta_x[static_cast<size_t>(idx)];
                c_ptr[stride * v + 1] = base_y[static_cast<size_t>(idx)] + step * delta_y[static_cast<size_t>(idx)];
            }
            if (std::all_of(affected.begin(), affected.end(), [&](const auto& element) {
                    const auto [vertices, was_positive] = element;
                    const auto [det, quality] = element_quality<width>(c_ptr, stride, vertices);
                    return std::isfinite(quality) && (!was_positive || det > 0.0) && quality >= before_min;
                })) {
                committed = true;
                break;
            }
            step *= 0.5;
        }
        if (!committed) {
            for (int64_t idx : moving_indices) {
                const int64_t v = centers_ptr[idx];
                c_ptr[stride * v]     = base_x[static_cast<size_t>(idx)];
                c_ptr[stride * v + 1] = base_y[static_cast<size_t>(idx)];
            }
            break;
        }
    }
}

void run_script_jacobi(ScriptModel& model, torch::Tensor coords,
                       torch::Tensor centers_cpu,
                       torch::Tensor offsets_cpu,
                       torch::Tensor indices_cpu,
                       torch::Tensor elements_cpu,
                       int64_t outer) {
    torch::NoGradGuard no_grad;
    const auto width = elements_cpu.size(1);
    TORCH_CHECK(width == 3 || width == 4, "Expected triangular or quadrilateral elements");
    AT_DISPATCH_FLOATING_TYPES(model.dtype, "script_jacobi", [&] {
        const auto run = width == 4 ? script_jacobi_loop<scalar_t, 4> : script_jacobi_loop<scalar_t, 3>;
        run(
            model, coords.data_ptr<double>(), coords.size(1), coords.size(0),
            centers_cpu.data_ptr<int64_t>(),
            offsets_cpu.data_ptr<int64_t>(),
            indices_cpu.data_ptr<int64_t>(),
            elements_cpu.data_ptr<int64_t>(),
            centers_cpu.size(0), elements_cpu.size(0),
            outer);
    });
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    pybind11::class_<DualMLP, std::shared_ptr<DualMLP>>(m, "DualMLP")
        .def(pybind11::init<const pybind11::dict&, const std::string&, bool>())
        .def_readonly("max_valence", &DualMLP::max_valence)
        .def("forward", &DualMLP::forward, pybind11::call_guard<torch::NoGradGuard>());
    pybind11::class_<ScriptModel, std::shared_ptr<ScriptModel>>(m, "ScriptModel")
        .def(pybind11::init<const std::string&, const std::string&, bool, int64_t>(),
             pybind11::arg("path"), pybind11::arg("device"), pybind11::arg("fp32"), pybind11::arg("max_valence") = 0)
        .def_readonly("max_valence", &ScriptModel::max_valence);
    m.def("run_jacobi", &run_jacobi);
    m.def("run_gauss_seidel_cpu", &run_gauss_seidel_cpu);
    m.def("run_script_gauss_seidel_cpu", &run_script_gauss_seidel_cpu);
    m.def("run_script_jacobi", &run_script_jacobi);
}
