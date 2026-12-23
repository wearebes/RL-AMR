// Candidate selection, positivity checks, and CPU FP64 Mesquite 2.3.0 smoothing (PR-CG & Smart Laplacian).
// Supports Gauss-Seidel (sequential) and Jacobi (OpenMP multi-core over 1-ring patches).
#include "Mesquite_all_headers.hpp"
#include "ElementQM.hpp"
#include "ObjectiveFunctionTemplate.hpp"
#include "SmartLaplacianSmoother.hpp"
#include "quad_quality.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace Mesquite;

namespace {

constexpr double kTwoSqrt3 = 3.4641016151377544;
constexpr int kJacobiStepAttempts = 10;

inline bool touches_free(const int64_t* t, const uint8_t* is_free, int width = 3) {
    return is_free[t[0]] || is_free[t[1]] || is_free[t[2]] || (width == 4 && is_free[t[3]]);
}

inline bool tri_quality_xy(const double* x, const int64_t* t, double& det, double& q) {
    const double* p0 = x + 3 * t[0];
    const double* p1 = x + 3 * t[1];
    const double* p2 = x + 3 * t[2];
    const double ux = p1[0] - p0[0], uy = p1[1] - p0[1];
    const double vx = p2[0] - p0[0], vy = p2[1] - p0[1];
    const double ex = ux - vx,       ey = uy - vy;
    det = ux * vy - uy * vx;
    const double denom = (ux * ux + vx * vx + ex * ex) + (uy * uy + vy * vy + ey * ey);
    q = denom > 0.0 ? kTwoSqrt3 * det / denom : -1.0;
    return std::isfinite(det) && std::isfinite(denom) && std::isfinite(q);
}

inline bool element_quality_xy(const double* x, const int64_t* nodes, int width, double& det, double& q) {
    if (width == 3) return tri_quality_xy(x, nodes, det, q);
    const double* points[4] = {x + 3 * nodes[0], x + 3 * nodes[1], x + 3 * nodes[2], x + 3 * nodes[3]};
    return quad_quality_xy(points, det, q);
}

// Regularized Mean Ratio metric & Soft-Min objective for PR-CG

class RegularizedMeanRatio : public ElementQM {
    double delta, alpha;

    bool quad_value(const MsqVertex* vertices, const size_t* index, double& quality,
                    Vector3D* gradient, MsqError& err) const {
        double corner_q[4];
        Vector3D du[4], dv[4];
        double minimum = std::numeric_limits<double>::infinity();
        for (int i = 0; i < 4; ++i) {
            const Vector3D u = vertices[index[(i + 1) % 4]] - vertices[index[i]];
            const Vector3D v = vertices[index[(i + 3) % 4]] - vertices[index[i]];
            const double norm2 = (u % u) + (v % v);
            const double det = u[0] * v[1] - u[1] * v[0];
            const double radius = std::hypot(det, 2.0 * delta);
            if (!(norm2 > 0.0) || !std::isfinite(norm2) || !std::isfinite(radius)) {
                MSQ_SETERR(err)("Undefined quadrilateral mean ratio", MsqError::INVALID_MESH);
                return false;
            }
            const double h = det >= 0.0 ? 0.5 * (det + radius) : 2.0 * delta * delta / (radius - det);
            const double q = 2.0 * h / norm2;
            if (!std::isfinite(q)) {
                MSQ_SETERR(err)("Nonfinite quadrilateral mean ratio", MsqError::INVALID_MESH);
                return false;
            }
            corner_q[i] = q;
            minimum = std::min(minimum, q);
            if (gradient) {
                du[i] = q * (Vector3D(v[1], -v[0], 0.0) / radius - 2.0 * u / norm2);
                dv[i] = q * (Vector3D(-u[1], u[0], 0.0) / radius - 2.0 * v / norm2);
                gradient[i] = Vector3D(0.0, 0.0, 0.0);
            }
        }
        // The nested soft minimum is equivalent to a soft minimum over every corner of the patch.
        double sum = 0.0;
        for (int i = 0; i < 4; ++i) {
            const double weight = std::exp(-alpha * (corner_q[i] - minimum));
            sum += weight;
            if (gradient) {
                gradient[i] -= (du[i] + dv[i]) * weight;
                gradient[(i + 1) % 4] += du[i] * weight;
                gradient[(i + 3) % 4] += dv[i] * weight;
            }
        }
        quality = minimum - std::log(sum) / alpha;
        if (gradient) {
            for (int i = 0; i < 4; ++i) gradient[i] /= sum;
        }
        return true;
    }

    bool element_value(PatchData& patch, size_t handle, double& quality,
                       Vector3D* gradient, MsqError& err) {
        const MsqVertex* vertices = patch.get_vertex_array(err);
        if (err) return false;
        const auto& element = patch.element_by_index(handle);
        const size_t* index = element.get_vertex_index_array();
        if (element.get_element_type() == QUADRILATERAL)
            return quad_value(vertices, index, quality, gradient, err);
        const Vector3D u = vertices[index[1]] - vertices[index[0]];
        const Vector3D v = (2.0 * (vertices[index[2]] - vertices[index[0]]) - u) / std::sqrt(3.0);
        const double norm2 = (u % u) + (v % v);
        const double determinant = u[0] * v[1] - u[1] * v[0];
        const double radius = std::hypot(determinant, 2.0 * delta);
        if (!(norm2 > 0.0) || !std::isfinite(norm2) || !std::isfinite(radius)) {
            MSQ_SETERR(err)("Undefined regularized mean ratio", MsqError::INVALID_MESH);
            return false;
        }
        const double h = (determinant >= 0.0)
                             ? 0.5 * (determinant + radius)
                             : 2.0 * delta * delta / (radius - determinant);
        quality = 2.0 * h / norm2;
        if (!std::isfinite(quality)) {
            MSQ_SETERR(err)("Nonfinite regularized mean ratio", MsqError::INVALID_MESH);
            return false;
        }
        if (gradient) {
            const Vector3D du = quality * (Vector3D(v[1], -v[0], 0.0) / radius - 2.0 * u / norm2);
            const Vector3D dv = quality * (Vector3D(-u[1], u[0], 0.0) / radius - 2.0 * v / norm2);
            gradient[0] = -du - dv / std::sqrt(3.0);
            gradient[1] = du - dv / std::sqrt(3.0);
            gradient[2] = 2.0 * dv / std::sqrt(3.0);
        }
        return true;
    }

public:
    RegularizedMeanRatio(double regularization_delta, double softmin_alpha)
        : delta(regularization_delta), alpha(softmin_alpha) {}
    std::string get_name() const override { return "Regularized Mean Ratio"; }
    int get_negate_flag() const override { return -1; }

    bool evaluate(PatchData& patch, size_t handle, double& quality, MsqError& err) override {
        return element_value(patch, handle, quality, nullptr, err);
    }

    bool evaluate_with_gradient(PatchData& patch, size_t handle, double& quality,
                                std::vector<size_t>& indices, std::vector<Vector3D>& gradient,
                                MsqError& err) override {
        Vector3D derivatives[4];
        if (!element_value(patch, handle, quality, derivatives, err)) return false;
        const auto& element = patch.element_by_index(handle);
        const size_t* index = element.get_vertex_index_array();
        const size_t width = element.get_element_type() == QUADRILATERAL ? 4 : 3;
        indices.clear();
        gradient.clear();
        for (size_t j = 0; j < width; ++j) {
            if (index[j] < patch.num_free_vertices()) {
                indices.push_back(index[j]);
                gradient.push_back(derivatives[j]);
            }
        }
        return true;
    }
};

class SoftMinObjective : public ObjectiveFunctionTemplate {
    double alpha;

    struct Evaluation {
        double quality, weight;
        std::vector<size_t> indices;
        std::vector<Vector3D> gradient;
    };

    bool calculate(EvalType type, PatchData& patch, double& value, bool free_only,
                   std::vector<Vector3D>* gradient, MsqError& err) {
        if (gradient) {
            gradient->assign(patch.num_free_vertices(), Vector3D(0.0, 0.0, 0.0));
        }
        if (type != CALCULATE) {
            MSQ_SETERR(err)("SoftMinObjective supports local patch evaluation only", MsqError::INVALID_STATE);
            return false;
        }
        QualityMetric* metric = get_quality_metric();
        std::vector<size_t> handles;
        metric->get_evaluations(patch, handles, free_only, err);
        if (err) return false;
        if (handles.empty()) {
            MSQ_SETERR(err)("SoftMinObjective has no element evaluations", MsqError::INVALID_STATE);
            return false;
        }

        std::vector<Evaluation> samples(handles.size());
        double minimum = std::numeric_limits<double>::infinity();
        for (size_t e = 0; e < handles.size(); ++e) {
            Evaluation& sample = samples[e];
            const bool valid = gradient
                                   ? metric->evaluate_with_gradient(patch, handles[e], sample.quality,
                                                                    sample.indices, sample.gradient, err)
                                   : metric->evaluate(patch, handles[e], sample.quality, err);
            if (err || !valid) return false;
            minimum = std::min(minimum, sample.quality);
        }

        double sum = 0.0;
        for (Evaluation& sample : samples) {
            sample.weight = std::exp(-alpha * (sample.quality - minimum));
            sum += sample.weight;
        }
        value = -minimum + std::log(sum) / alpha;

        if (gradient) {
            for (const Evaluation& sample : samples) {
                const double weight = sample.weight / sum;
                for (size_t j = 0; j < sample.indices.size(); ++j) {
                    (*gradient)[sample.indices[j]] -= weight * sample.gradient[j];
                }
            }
        }
        return true;
    }

public:
    SoftMinObjective(QualityMetric* metric, double softmin_alpha)
        : ObjectiveFunctionTemplate(metric), alpha(softmin_alpha) {}
    ObjectiveFunction* clone() const override { return new SoftMinObjective(get_quality_metric(), alpha); }
    void clear() override {}

    bool evaluate(EvalType type, PatchData& patch, double& value, bool free_only,
                  MsqError& err) override {
        return calculate(type, patch, value, free_only, nullptr, err);
    }

    bool evaluate_with_gradient(EvalType type, PatchData& patch, double& value,
                                std::vector<Vector3D>& gradient, MsqError& err) override {
        return calculate(type, patch, value, true, &gradient, err);
    }
};

// Both methods use the same Mesquite queue and iteration policy.
struct Solver {
    int method, inner_limit;
    double delta, alpha, plane_z;
    int width;

    EntityTopology topology() const { return width == 4 ? QUADRILATERAL : TRIANGLE; }

    void run(ArrayMesh& mesh, int sweeps) const {
        PlanarDomain plane(PlanarDomain::XY, plane_z);
        MeshDomainAssoc domain(&mesh, &plane);
        TerminationCriterion inner, outer;
        inner.add_iteration_limit(method == 0 ? inner_limit : 1);
        outer.add_iteration_limit(sweeps);

        auto optimize = [&](QualityImprover& smoother) {
            smoother.set_inner_termination_criterion(&inner);
            smoother.set_outer_termination_criterion(&outer);
            MsqError err;
            InstructionQueue queue;
            queue.set_master_quality_improver(&smoother, err);
            if (!err) queue.run_instructions(&domain, err);
            if (err) {
                std::ostringstream message;
                message << err;
                throw std::runtime_error(message.str());
            }
        };

        if (method == 0) {
            RegularizedMeanRatio metric(delta, alpha);
            SoftMinObjective objective(&metric, alpha);
            ConjugateGradient prcg(&objective);
            prcg.use_element_on_vertex_patch();
            optimize(prcg);
        } else {
            SmartLaplacianSmoother laplacian;
            optimize(laplacian);
        }
    }
};

// ArrayMesh borrows these buffers. Keep global vertex order for Gauss-Seidel.
struct Patch {
    std::vector<int64_t> vertices;
    std::vector<unsigned long> conn;
    std::vector<int> fixed;
    std::vector<double> xyz;

    void add_ring_element(const int64_t* t, int width) {
        for (int j = 0; j < width; ++j) {
            auto pos = std::find(vertices.begin(), vertices.end(), t[j]);
            conn.push_back(pos - vertices.begin());
            if (pos == vertices.end()) {
                vertices.push_back(t[j]);
                fixed.push_back(1);
            }
        }
    }

    void load(const double* x) {
        xyz.resize(3 * vertices.size());
        for (size_t i = 0; i < vertices.size(); ++i)
            std::copy_n(x + 3 * vertices[i], 3, xyz.data() + 3 * i);
    }

    bool ring_stats(int width, int& inv, double& q_min) const {
        inv = 0;
        q_min = std::numeric_limits<double>::infinity();
        for (size_t e = 0; e < conn.size(); e += width) {
            int64_t t[4];
            for (int j = 0; j < width; ++j) t[j] = static_cast<int64_t>(conn[e + j]);
            double det = 0.0, q = 0.0;
            if (!element_quality_xy(xyz.data(), t, width, det, q)) return false;
            if (det <= 0.0) ++inv;
            if (q < q_min) q_min = q;
        }
        return true;
    }

    void solve(const Solver& solver, const double* x, int sweeps) {
        load(x);
        ArrayMesh mesh(3, vertices.size(), xyz.data(), fixed.data(),
                       conn.size() / solver.width, solver.topology(), conn.data());
        solver.run(mesh, sweeps);
    }
};

void gauss_seidel(const Solver& solver, int64_t nv, double* x, int64_t ne,
                  const int64_t* tri, const uint8_t* is_free, int sweeps) {
    Patch patch;
    const int width = solver.width;
    std::vector<unsigned long> local(nv);
    for (int64_t e = 0; e < ne; ++e) {
        const auto* t = tri + width * e;
        if (!touches_free(t, is_free, width)) continue;
        patch.conn.insert(patch.conn.end(), t, t + width);
        for (int k = 0; k < width; ++k) local[t[k]] = 1;
    }
    if (patch.conn.empty()) return;
    for (int64_t v = 0; v < nv; ++v) {
        if (!local[v]) continue;
        local[v] = patch.vertices.size();
        patch.vertices.push_back(v);
        patch.fixed.push_back(!is_free[v]);
    }
    for (auto& v : patch.conn) v = local[v];

    patch.solve(solver, x, sweeps);
    for (size_t i = 0; i < patch.vertices.size(); ++i) {
        if (patch.fixed[i]) continue;
        const double* point = patch.xyz.data() + 3 * i;
        if (!std::all_of(point, point + 3, [](double v) { return std::isfinite(v); }))
            throw std::runtime_error("Mesquite produced nonfinite coordinates");
    }
    for (size_t i = 0; i < patch.vertices.size(); ++i) {
        if (!patch.fixed[i]) std::copy_n(patch.xyz.data() + 3 * i, 3, x + 3 * patch.vertices[i]);
    }
}

#ifdef _OPENMP
// Each thread solves a one-free-vertex patch against the same frozen coordinates.
void jacobi(const Solver& solver, int64_t nv, double* x, int64_t ne,
            const int64_t* tri, const uint8_t* is_free, int sweeps, int threads) {
    const int width = solver.width;
    std::vector<Patch> patches;
    std::vector<int64_t> slot(nv, -1);
    std::vector<const int64_t*> touched;
    for (int64_t e = 0; e < ne; ++e) {
        const auto* t = tri + width * e;
        if (!touches_free(t, is_free, width)) continue;
        touched.push_back(t);
        for (int k = 0; k < width; ++k) {
            const auto v = t[k];
            if (!is_free[v]) continue;
            if (slot[v] < 0) {
                slot[v] = patches.size();
                patches.emplace_back();
                patches.back().vertices.push_back(v);
                patches.back().fixed.push_back(0);
            }
            patches[slot[v]].add_ring_element(t, width);
        }
    }

    if (!threads) threads = omp_get_max_threads();
    std::vector<std::array<double, 2>> base(patches.size());
    std::vector<uint8_t> moving_vertices(static_cast<size_t>(nv), 0);
    std::vector<size_t> moving_patches;
    std::vector<std::pair<const int64_t*, bool>> affected;

    for (int sweep = 0; sweep < sweeps; ++sweep) {
        std::exception_ptr failure;
#pragma omp parallel for schedule(static) num_threads(threads)
        for (int64_t i = 0; i < static_cast<int64_t>(patches.size()); ++i) {
            auto& p = patches[i];
            std::copy_n(x + 3 * p.vertices.front(), 2, base[i].begin());
            p.load(x);
            int before_inv = 0, after_inv = 0;
            double before_q = 0.0, after_q = 0.0;
            const bool before_ok = p.ring_stats(width, before_inv, before_q);
            try {
                ArrayMesh mesh(3, p.vertices.size(), p.xyz.data(), p.fixed.data(),
                               p.conn.size() / width, solver.topology(), p.conn.data());
                solver.run(mesh, 1);
            } catch (...) {
#pragma omp critical
                {
                    if (!failure) failure = std::current_exception();
                }
                continue;
            }
            if (!before_ok || !std::isfinite(p.xyz[0]) || !std::isfinite(p.xyz[1]) ||
                !p.ring_stats(width, after_inv, after_q) || after_inv > before_inv || after_q < before_q) {
                std::copy_n(base[i].begin(), 2, p.xyz.begin());
            }
        }
        if (failure) std::rethrow_exception(failure);

        std::fill(moving_vertices.begin(), moving_vertices.end(), 0);
        moving_patches.clear();
        for (size_t i = 0; i < patches.size(); ++i) {
            const auto& next = patches[i].xyz;
            if (next[0] != base[i][0] || next[1] != base[i][1]) {
                moving_vertices[static_cast<size_t>(patches[i].vertices.front())] = 1;
                moving_patches.push_back(i);
            }
        }
        if (moving_patches.empty()) break;

        affected.clear();
        double before_min = std::numeric_limits<double>::infinity();
        bool valid_before = true;
        for (size_t e = 0; e < touched.size(); ++e) {
            const int64_t* t = touched[e];
            if (std::none_of(t, t + width, [&](int64_t v) { return moving_vertices[v] != 0; })) {
                continue;
            }
            double det = 0.0, q = 0.0;
            if (!element_quality_xy(x, t, width, det, q)) {
                valid_before = false;
                break;
            }
            if (q < before_min) before_min = q;
            affected.emplace_back(t, det > 0.0);
        }
        if (!valid_before) break;

        // A simultaneous update can degrade or invert a shared triangle even if each 1-ring solve passed.
        bool accepted = false;
        double step = 1.0;
        for (int attempt = 0; attempt < kJacobiStepAttempts; ++attempt) {
            for (size_t k = 0; k < moving_patches.size(); ++k) {
                const size_t idx = moving_patches[k];
                double* dst = x + 3 * patches[idx].vertices.front();
                dst[0] = base[idx][0] + step * (patches[idx].xyz[0] - base[idx][0]);
                dst[1] = base[idx][1] + step * (patches[idx].xyz[1] - base[idx][1]);
            }
            accepted = std::all_of(
                affected.begin(), affected.end(),
                [&](const std::pair<const int64_t*, bool>& item) {
                    double det = 0.0, q = 0.0;
                    return element_quality_xy(x, item.first, width, det, q) &&
                           (!item.second || det > 0.0) && q >= before_min;
                });
            if (accepted) break;
            step *= 0.5;
        }
        if (!accepted) {
            for (size_t k = 0; k < moving_patches.size(); ++k) {
                const size_t idx = moving_patches[k];
                std::copy_n(base[idx].begin(), 2, x + 3 * patches[idx].vertices.front());
            }
            return;
        }
    }
}
#endif

}  // namespace

// Exported C ABI

extern "C" {

int32_t mesh_smoothing_abi_version() {
    return 3;
}

int32_t mesh_smoothing_has_openmp() {
#ifdef _OPENMP
    return 1;
#else
    return 0;
#endif
}

// Select free vertices in global ID order, subject to the budget.
int64_t mesh_select_candidates(
    int64_t nv, const double* x,
    int64_t ne, const int64_t* tri,
    const uint8_t* fixed,
    double quality_threshold,
    int64_t budget,
    uint8_t* out_is_free,
    int64_t* out_selected) {
    if (!x || nv <= 0 || !tri || ne <= 0 || !fixed || !out_is_free || !out_selected) {
        return 0;
    }

    const bool select_all = quality_threshold >= 1.0;
    std::fill_n(out_is_free, nv, select_all);
    const int64_t scan_count = select_all ? 0 : ne;
    for (int64_t e = 0; e < scan_count; ++e) {
        const auto* t = tri + 3 * e;
        double det = 0.0, q = 0.0;
        if (!tri_quality_xy(x, t, det, q) || !(det > 0.0) || q < quality_threshold) {
            out_is_free[t[0]] = out_is_free[t[1]] = out_is_free[t[2]] = 1;
        }
    }

    const int64_t limit = budget > 0 ? budget : nv;
    int64_t count = 0;
    for (int64_t v = 0; v < nv; ++v) {
        out_is_free[v] = out_is_free[v] && !fixed[v] && count < limit;
        if (out_is_free[v]) out_selected[count++] = v;
    }
    return count;
}

// Returns 1 if touched triangles stay finite, preserve positive area, and do not degrade minimum quality.
int32_t mesh_check_commit(
    int64_t nv, const double* x_before, const double* x_after,
    int64_t ne, const int64_t* tri,
    const uint8_t* is_free) {
    if (!x_before || !x_after || nv <= 0 || !tri || ne <= 0 || !is_free) {
        return 0;
    }
    double before_min = std::numeric_limits<double>::infinity();
    double after_min = std::numeric_limits<double>::infinity();
    for (int64_t e = 0; e < ne; ++e) {
        const auto* t = tri + 3 * e;
        if (!touches_free(t, is_free)) continue;
        double b_det = 0.0, b_q = 0.0, a_det = 0.0, a_q = 0.0;
        if (!tri_quality_xy(x_before, t, b_det, b_q) || !tri_quality_xy(x_after, t, a_det, a_q))
            return 0;
        if (b_det > 0.0 && !(a_det > 0.0))
            return 0;
        if (b_q < before_min) before_min = b_q;
        if (a_q < after_min) after_min = a_q;
    }
    return !(after_min < before_min);
}

static int smooth_elements(
    int64_t nv, double* x,
    int64_t ne, const int64_t* tri,
    const uint8_t* is_free,
    int32_t method,       // 0 = prcg, 1 = smart_laplacian
    int32_t scheme,       // 0 = gauss_seidel, 1 = jacobi
    int32_t num_threads,  // 0 = default OpenMP threads, >= 1 = explicit count
    int32_t inner_limit,
    int32_t outer_limit,
    double delta,
    double alpha,
    char* error, uint64_t error_size, int width) {
    if (error && error_size > 0) error[0] = 0;

    auto fail = [&](int code, const char* msg) {
        if (error && error_size > 0) {
            std::snprintf(error, static_cast<size_t>(error_size), "%s", msg);
        }
        return code;
    };

    if (!x || nv <= 0 || !tri || ne <= 0 || !is_free ||
        (method != 0 && method != 1) || (scheme != 0 && scheme != 1) ||
        num_threads < 0 || outer_limit < 1) {
        return fail(3, "Invalid arguments to mesh_smooth");
    }

    if (method == 0 && (inner_limit < 1 || !std::isfinite(delta) || delta <= 0.0 ||
                        !std::isfinite(alpha) || alpha <= 0.0)) {
        return fail(3, "PR-CG requires inner_limit >= 1, delta > 0, alpha > 0");
    }

    const Solver solver{method, inner_limit, delta, alpha, x[2], width};
    try {
        if (scheme == 0) {
            gauss_seidel(solver, nv, x, ne, tri, is_free, outer_limit);
        } else {
#ifdef _OPENMP
            jacobi(solver, nv, x, ne, tri, is_free, outer_limit, num_threads);
#else
            return fail(3, "Traditional Jacobi requires libmesh_smoothing built with OpenMP");
#endif
        }
        return 0;
    } catch (const std::exception& e) {
        return fail(4, e.what());
    } catch (...) {
        return fail(4, "Unknown Mesquite exception");
    }
}

int mesh_smooth(int64_t nv, double* x, int64_t ne, const int64_t* elements, const uint8_t* is_free,
                int32_t method, int32_t scheme, int32_t threads, int32_t inner, int32_t outer,
                double delta, double alpha, char* error, uint64_t error_size) {
    return smooth_elements(nv, x, ne, elements, is_free, method, scheme, threads, inner, outer,
                           delta, alpha, error, error_size, 3);
}

int mesh_smooth_quads(int64_t nv, double* x, int64_t ne, const int64_t* elements, const uint8_t* is_free,
                      int32_t method, int32_t scheme, int32_t threads, int32_t inner, int32_t outer,
                      double delta, double alpha, char* error, uint64_t error_size) {
    return smooth_elements(nv, x, ne, elements, is_free, method, scheme, threads, inner, outer,
                           delta, alpha, error, error_size, 4);
}

}  // extern "C"
