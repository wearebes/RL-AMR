// Traditional CPU FP64 Mesquite 2.3.0 smoothing (PR-CG & Smart Laplacian).
// Supports Gauss-Seidel (sequential) and Jacobi (OpenMP multi-core over 1-ring patches).
#include "Mesquite_all_headers.hpp"
#include "ElementQM.hpp"
#include "ObjectiveFunctionTemplate.hpp"
#include "SmartLaplacianSmoother.hpp"

#if defined(_OPENMP)
#include <omp.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

using namespace Mesquite;

namespace {

// -----------------------------------------------------------------------------
// Shared submesh (Gauss-Seidel) and 1-ring patch (Jacobi) helpers
// -----------------------------------------------------------------------------

struct ActiveSubmesh {
    std::vector<int64_t> sub_to_global;
    std::vector<double> x;
    std::vector<int> fixed;
    std::vector<unsigned long> conn;
    std::vector<size_t> free_slots;

    size_t num_vertices() const { return sub_to_global.size(); }
    size_t num_elements() const { return conn.size() / 3; }
};

bool build_active_submesh(int64_t nv, const double* x, int64_t ne, const int64_t* tri,
                          const uint8_t* is_free, ActiveSubmesh& sub) {
    std::vector<uint8_t> in_sub(static_cast<size_t>(nv), 0);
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

bool commit_active_submesh(const ActiveSubmesh& sub, double* x) {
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

struct OneRingPatch {
    int64_t center = -1;
    std::vector<int64_t> verts;       // verts[0] == center
    std::vector<int> fixed;           // fixed[0] == 0, fixed[1..] == 1
    std::vector<unsigned long> conn;  // 3 * num_tris local indices into verts
};

inline bool tri_positive_xy(const double* x, int64_t a, int64_t b, int64_t c) {
    const double* p0 = x + 3 * a;
    const double* p1 = x + 3 * b;
    const double* p2 = x + 3 * c;
    const double det = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]);
    return std::isfinite(det) && det > 0.0;
}

bool build_one_ring_patches(int64_t nv, const double* x, int64_t ne, const int64_t* tri,
                            const uint8_t* is_free,
                            std::vector<OneRingPatch>& patches,
                            std::vector<int64_t>& guarded_tris) {
    std::vector<std::vector<int64_t>> incident(static_cast<size_t>(nv));
    guarded_tris.clear();
    for (int64_t e = 0; e < ne; ++e) {
        const int64_t a = tri[3 * e], b = tri[3 * e + 1], c = tri[3 * e + 2];
        if (is_free[a]) incident[static_cast<size_t>(a)].push_back(e);
        if (is_free[b]) incident[static_cast<size_t>(b)].push_back(e);
        if (is_free[c]) incident[static_cast<size_t>(c)].push_back(e);
        if ((is_free[a] || is_free[b] || is_free[c]) && tri_positive_xy(x, a, b, c)) {
            guarded_tris.push_back(e);
        }
    }

    patches.clear();
    for (int64_t v = 0; v < nv; ++v) {
        if (!is_free[v]) continue;
        const auto& inc = incident[static_cast<size_t>(v)];
        if (inc.empty()) continue;

        OneRingPatch p;
        p.center = v;
        p.verts.push_back(v);
        for (int64_t e : inc) {
            for (int k = 0; k < 3; ++k) {
                const int64_t nb = tri[3 * e + k];
                bool seen = false;
                for (int64_t existing : p.verts) {
                    if (existing == nb) {
                        seen = true;
                        break;
                    }
                }
                if (!seen) p.verts.push_back(nb);
            }
        }
        p.fixed.assign(p.verts.size(), 1);
        p.fixed[0] = 0;
        p.conn.resize(3 * inc.size());
        for (size_t t = 0; t < inc.size(); ++t) {
            const int64_t e = inc[t];
            for (int k = 0; k < 3; ++k) {
                const int64_t g = tri[3 * e + k];
                for (size_t idx = 0; idx < p.verts.size(); ++idx) {
                    if (p.verts[idx] == g) {
                        p.conn[3 * t + k] = static_cast<unsigned long>(idx);
                        break;
                    }
                }
            }
        }
        patches.push_back(std::move(p));
    }
    return !patches.empty();
}

bool commit_jacobi_sweep(const std::vector<OneRingPatch>& patches,
                         const std::vector<double>& next_xy,
                         const int64_t* tri,
                         const std::vector<int64_t>& guarded_tris,
                         double* x) {
    const size_t n = patches.size();
    std::vector<double> base_xy(2 * n);
    bool any_delta = false;
    for (size_t i = 0; i < n; ++i) {
        const int64_t v = patches[i].center;
        base_xy[2 * i] = x[3 * v];
        base_xy[2 * i + 1] = x[3 * v + 1];
        if (!std::isfinite(next_xy[2 * i]) || !std::isfinite(next_xy[2 * i + 1])) return false;
        if (next_xy[2 * i] != base_xy[2 * i] || next_xy[2 * i + 1] != base_xy[2 * i + 1]) {
            any_delta = true;
        }
    }
    if (!any_delta) return false;

    double step = 1.0;
    for (int attempt = 0; attempt < 10; ++attempt) {
        for (size_t i = 0; i < n; ++i) {
            const int64_t v = patches[i].center;
            x[3 * v] = base_xy[2 * i] + step * (next_xy[2 * i] - base_xy[2 * i]);
            x[3 * v + 1] = base_xy[2 * i + 1] + step * (next_xy[2 * i + 1] - base_xy[2 * i + 1]);
        }
        bool ok = true;
        for (int64_t e : guarded_tris) {
            if (!tri_positive_xy(x, tri[3 * e], tri[3 * e + 1], tri[3 * e + 2])) {
                ok = false;
                break;
            }
        }
        if (ok) return true;
        step *= 0.5;
    }

    for (size_t i = 0; i < n; ++i) {
        const int64_t v = patches[i].center;
        x[3 * v] = base_xy[2 * i];
        x[3 * v + 1] = base_xy[2 * i + 1];
    }
    return false;
}

std::string msq_err_text(const MsqError& err) {
    std::ostringstream ss;
    ss << err;
    return ss.str();
}

// -----------------------------------------------------------------------------
// Regularized Mean Ratio metric & Soft-Min objective for PR-CG
// -----------------------------------------------------------------------------

class RegularizedMeanRatio : public ElementQM {
    double delta;

    bool element_value(PatchData& patch, size_t handle, double& quality,
                       Vector3D* gradient, MsqError& err) {
        const MsqVertex* vertices = patch.get_vertex_array(err);
        if (err) return false;
        const size_t* index = patch.element_by_index(handle).get_vertex_index_array();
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
    explicit RegularizedMeanRatio(double regularization_delta) : delta(regularization_delta) {}
    std::string get_name() const override { return "Regularized Mean Ratio"; }
    int get_negate_flag() const override { return -1; }

    bool evaluate(PatchData& patch, size_t handle, double& quality, MsqError& err) override {
        return element_value(patch, handle, quality, nullptr, err);
    }

    bool evaluate_with_gradient(PatchData& patch, size_t handle, double& quality,
                                std::vector<size_t>& indices, std::vector<Vector3D>& gradient,
                                MsqError& err) override {
        Vector3D derivatives[3];
        if (!element_value(patch, handle, quality, derivatives, err)) return false;
        const size_t* index = patch.element_by_index(handle).get_vertex_index_array();
        indices.clear();
        gradient.clear();
        for (size_t j = 0; j < 3; ++j) {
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
        double quality;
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
        for (const Evaluation& sample : samples) {
            sum += std::exp(-alpha * (sample.quality - minimum));
        }
        value = -minimum + std::log(sum) / alpha;

        if (gradient) {
            for (const Evaluation& sample : samples) {
                const double weight = std::exp(-alpha * (sample.quality - minimum)) / sum;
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

// -----------------------------------------------------------------------------
// Solvers: PR-CG (method = 0) and Smart Laplacian (method = 1)
// -----------------------------------------------------------------------------

int run_mesquite_prcg(int64_t nv, double* x, int64_t ne, const int64_t* tri,
                      const uint8_t* is_free, int32_t scheme, int32_t num_threads,
                      int32_t inner_limit, int32_t outer_limit,
                      double delta, double alpha, std::string& err_msg) {
    if (inner_limit < 1 || !std::isfinite(delta) || delta <= 0.0 ||
        !std::isfinite(alpha) || alpha <= 0.0) {
        err_msg = "PR-CG requires inner_limit >= 1, delta > 0, alpha > 0";
        return 3;
    }

    const double plane_z = x[2];

    if (scheme == 0) {
        ActiveSubmesh sub;
        if (!build_active_submesh(nv, x, ne, tri, is_free, sub)) return 0;

        try {
            ArrayMesh mesh(3, sub.num_vertices(), sub.x.data(), sub.fixed.data(),
                           sub.num_elements(), TRIANGLE, sub.conn.data());
            PlanarDomain plane(PlanarDomain::XY, plane_z);
            MeshDomainAssoc assoc(&mesh, &plane);
            MsqError err;

            RegularizedMeanRatio metric(delta);
            SoftMinObjective objective(&metric, alpha);
            ConjugateGradient prcg(&objective);
            prcg.use_element_on_vertex_patch();
            prcg.do_gauss_optimization();

            TerminationCriterion inner, outer;
            inner.add_iteration_limit(inner_limit);
            outer.add_iteration_limit(outer_limit);
            prcg.set_inner_termination_criterion(&inner);
            prcg.set_outer_termination_criterion(&outer);

            InstructionQueue queue;
            queue.set_master_quality_improver(&prcg, err);
            if (err) { err_msg = msq_err_text(err); return 4; }
            queue.run_instructions(&assoc, err);
            if (err) { err_msg = msq_err_text(err); return 4; }

            if (!commit_active_submesh(sub, x)) {
                err_msg = "PR-CG produced nonfinite coordinates";
                return 4;
            }
            return 0;
        } catch (const std::exception& e) {
            err_msg = e.what();
            return 4;
        } catch (...) {
            err_msg = "Unknown exception in run_mesquite_prcg (Gauss-Seidel)";
            return 4;
        }
    }

    std::vector<OneRingPatch> patches;
    std::vector<int64_t> guarded_tris;
    if (!build_one_ring_patches(nv, x, ne, tri, is_free, patches, guarded_tris)) return 0;

    const int64_t np = static_cast<int64_t>(patches.size());
    std::vector<double> next_xy(2 * static_cast<size_t>(np), 0.0);
#if defined(_OPENMP)
    const int threads = (num_threads > 0) ? num_threads : omp_get_max_threads();
#else
    (void)num_threads;
#endif

    for (int32_t outer_it = 0; outer_it < outer_limit; ++outer_it) {
        int failed = 0;
        std::string first_err;

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
        for (int64_t i = 0; i < np; ++i) {
            try {
                const auto& p = patches[static_cast<size_t>(i)];
                std::vector<double> px(3 * p.verts.size());
                for (size_t k = 0; k < p.verts.size(); ++k) {
                    std::memcpy(&px[3 * k], x + 3 * p.verts[k], 3 * sizeof(double));
                }

                ArrayMesh mesh(3, p.verts.size(), px.data(), p.fixed.data(),
                               p.conn.size() / 3, TRIANGLE, p.conn.data());
                PlanarDomain plane(PlanarDomain::XY, plane_z);
                MeshDomainAssoc assoc(&mesh, &plane);
                MsqError err;

                RegularizedMeanRatio metric(delta);
                SoftMinObjective objective(&metric, alpha);
                ConjugateGradient prcg(&objective);
                prcg.use_element_on_vertex_patch();

                TerminationCriterion inner, outer;
                inner.add_iteration_limit(inner_limit);
                outer.add_iteration_limit(1);
                prcg.set_inner_termination_criterion(&inner);
                prcg.set_outer_termination_criterion(&outer);

                InstructionQueue queue;
                queue.set_master_quality_improver(&prcg, err);
                if (!err) queue.run_instructions(&assoc, err);
                if (err) {
#if defined(_OPENMP)
#pragma omp critical
#endif
                    {
                        if (!failed) {
                            failed = 1;
                            first_err = msq_err_text(err);
                        }
                    }
                    continue;
                }
                next_xy[2 * static_cast<size_t>(i)] = px[0];
                next_xy[2 * static_cast<size_t>(i) + 1] = px[1];
            } catch (const std::exception& e) {
#if defined(_OPENMP)
#pragma omp critical
#endif
                {
                    if (!failed) {
                        failed = 1;
                        first_err = e.what();
                    }
                }
            } catch (...) {
#if defined(_OPENMP)
#pragma omp critical
#endif
                {
                    if (!failed) {
                        failed = 1;
                        first_err = "Unknown exception in PR-CG Jacobi";
                    }
                }
            }
        }

        if (failed) {
            err_msg = first_err;
            return 4;
        }
        if (!commit_jacobi_sweep(patches, next_xy, tri, guarded_tris, x)) {
            break;
        }
    }
    return 0;
}

int run_mesquite_smart_laplacian(int64_t nv, double* x, int64_t ne, const int64_t* tri,
                                 const uint8_t* is_free, int32_t scheme, int32_t num_threads,
                                 int32_t outer_limit, std::string& err_msg) {
    const double plane_z = x[2];

    if (scheme == 0) {
        ActiveSubmesh sub;
        if (!build_active_submesh(nv, x, ne, tri, is_free, sub)) return 0;

        try {
            ArrayMesh mesh(3, sub.num_vertices(), sub.x.data(), sub.fixed.data(),
                           sub.num_elements(), TRIANGLE, sub.conn.data());
            PlanarDomain plane(PlanarDomain::XY, plane_z);
            MeshDomainAssoc assoc(&mesh, &plane);
            MsqError err;

            SmartLaplacianSmoother smoother;
            smoother.do_gauss_optimization();
            TerminationCriterion inner, outer;
            inner.add_iteration_limit(1);
            outer.add_iteration_limit(outer_limit);
            smoother.set_inner_termination_criterion(&inner);
            smoother.set_outer_termination_criterion(&outer);

            InstructionQueue queue;
            queue.set_master_quality_improver(&smoother, err);
            if (err) { err_msg = msq_err_text(err); return 4; }
            queue.run_instructions(&assoc, err);
            if (err) { err_msg = msq_err_text(err); return 4; }

            if (!commit_active_submesh(sub, x)) {
                err_msg = "SmartLaplacian produced nonfinite coordinates";
                return 4;
            }
            return 0;
        } catch (const std::exception& e) {
            err_msg = e.what();
            return 4;
        } catch (...) {
            err_msg = "Unknown exception in run_mesquite_smart_laplacian (Gauss-Seidel)";
            return 4;
        }
    }

    std::vector<OneRingPatch> patches;
    std::vector<int64_t> guarded_tris;
    if (!build_one_ring_patches(nv, x, ne, tri, is_free, patches, guarded_tris)) return 0;

    const int64_t np = static_cast<int64_t>(patches.size());
    std::vector<double> next_xy(2 * static_cast<size_t>(np), 0.0);
#if defined(_OPENMP)
    const int threads = (num_threads > 0) ? num_threads : omp_get_max_threads();
#else
    (void)num_threads;
#endif

    for (int32_t outer_it = 0; outer_it < outer_limit; ++outer_it) {
        int failed = 0;
        std::string first_err;

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
        for (int64_t i = 0; i < np; ++i) {
            try {
                const auto& p = patches[static_cast<size_t>(i)];
                std::vector<double> px(3 * p.verts.size());
                for (size_t k = 0; k < p.verts.size(); ++k) {
                    std::memcpy(&px[3 * k], x + 3 * p.verts[k], 3 * sizeof(double));
                }

                ArrayMesh mesh(3, p.verts.size(), px.data(), p.fixed.data(),
                               p.conn.size() / 3, TRIANGLE, p.conn.data());
                PlanarDomain plane(PlanarDomain::XY, plane_z);
                MeshDomainAssoc assoc(&mesh, &plane);
                MsqError err;

                SmartLaplacianSmoother smoother;
                TerminationCriterion inner, outer;
                inner.add_iteration_limit(1);
                outer.add_iteration_limit(1);
                smoother.set_inner_termination_criterion(&inner);
                smoother.set_outer_termination_criterion(&outer);

                InstructionQueue queue;
                queue.set_master_quality_improver(&smoother, err);
                if (!err) queue.run_instructions(&assoc, err);
                if (err) {
#if defined(_OPENMP)
#pragma omp critical
#endif
                    {
                        if (!failed) {
                            failed = 1;
                            first_err = msq_err_text(err);
                        }
                    }
                    continue;
                }
                next_xy[2 * static_cast<size_t>(i)] = px[0];
                next_xy[2 * static_cast<size_t>(i) + 1] = px[1];
            } catch (const std::exception& e) {
#if defined(_OPENMP)
#pragma omp critical
#endif
                {
                    if (!failed) {
                        failed = 1;
                        first_err = e.what();
                    }
                }
            } catch (...) {
#if defined(_OPENMP)
#pragma omp critical
#endif
                {
                    if (!failed) {
                        failed = 1;
                        first_err = "Unknown exception in SmartLaplacian Jacobi";
                    }
                }
            }
        }

        if (failed) {
            err_msg = first_err;
            return 4;
        }
        if (!commit_jacobi_sweep(patches, next_xy, tri, guarded_tris, x)) {
            break;
        }
    }
    return 0;
}

}  // namespace

// -----------------------------------------------------------------------------
// Exported C ABI
// -----------------------------------------------------------------------------

extern "C" {

int32_t mesh_smoothing_abi_version() {
    return 2;
}

int32_t mesh_smoothing_has_openmp() {
#if defined(_OPENMP)
    return 1;
#else
    return 0;
#endif
}

// Single-pass C++ quality scan + candidate vertex selection.
// Writes 0/1 flags to out_is_free (length nv) and selected vertex indices to out_selected (length nv).
// Returns the number of selected free vertices.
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

    std::memset(out_is_free, 0, static_cast<size_t>(nv));

    if (quality_threshold >= 1.0) {
        int64_t count = 0;
        for (int64_t v = 0; v < nv; ++v) {
            if (!fixed[v]) {
                out_is_free[v] = 1;
                out_selected[count++] = v;
                if (budget > 0 && count >= budget) break;
            }
        }
        return count;
    }

    constexpr double kTwoSqrt3 = 3.4641016151377544;
    for (int64_t e = 0; e < ne; ++e) {
        const int64_t a = tri[3 * e];
        const int64_t b = tri[3 * e + 1];
        const int64_t c = tri[3 * e + 2];
        const double* p0 = x + 3 * a;
        const double* p1 = x + 3 * b;
        const double* p2 = x + 3 * c;

        const double e01x = p1[0] - p0[0], e01y = p1[1] - p0[1];
        const double e12x = p2[0] - p1[0], e12y = p2[1] - p1[1];
        const double e20x = p0[0] - p2[0], e20y = p0[1] - p2[1];

        const double det = e01x * (p2[1] - p0[1]) - e01y * (p2[0] - p0[0]);
        const double denom = e01x * e01x + e01y * e01y +
                             e12x * e12x + e12y * e12y +
                             e20x * e20x + e20y * e20y;
        const bool bad = !(det > 0.0) || !(denom > 0.0) ||
                         !std::isfinite(det) || !std::isfinite(denom) ||
                         (kTwoSqrt3 * det < quality_threshold * denom);
        if (bad) {
            if (!fixed[a]) out_is_free[a] = 1;
            if (!fixed[b]) out_is_free[b] = 1;
            if (!fixed[c]) out_is_free[c] = 1;
        }
    }

    int64_t count = 0;
    for (int64_t v = 0; v < nv; ++v) {
        if (out_is_free[v]) {
            if (budget > 0 && count >= budget) {
                out_is_free[v] = 0;
            } else {
                out_selected[count++] = v;
            }
        }
    }
    return count;
}

// Single-pass C++ inversion check after moving selected vertices.
// Returns 1 if no previously positive triangle touching any free vertex became non-positive/non-finite.
int32_t mesh_check_positive(
    int64_t nv, const double* x_before, const double* x_after,
    int64_t ne, const int64_t* tri,
    const uint8_t* is_free) {
    if (!x_before || !x_after || nv <= 0 || !tri || ne <= 0 || !is_free) {
        return 0;
    }
    for (int64_t e = 0; e < ne; ++e) {
        const int64_t a = tri[3 * e];
        const int64_t b = tri[3 * e + 1];
        const int64_t c = tri[3 * e + 2];
        if (!is_free[a] && !is_free[b] && !is_free[c]) continue;
        if (tri_positive_xy(x_before, a, b, c) && !tri_positive_xy(x_after, a, b, c)) {
            return 0;
        }
    }
    return 1;
}

int mesh_smooth(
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
    char* error, uint64_t error_size) {
    if (error && error_size > 0) error[0] = 0;

    auto fail = [&](int code, const std::string& msg) {
        if (error && error_size > 0) {
            std::snprintf(error, static_cast<size_t>(error_size), "%s", msg.c_str());
        }
        return code;
    };

    if (!x || nv <= 0 || !tri || ne <= 0 || !is_free ||
        (method != 0 && method != 1) || (scheme != 0 && scheme != 1) ||
        num_threads < 0 || outer_limit < 1) {
        return fail(3, "Invalid arguments to mesh_smooth");
    }

    if (scheme == 1 && !mesh_smoothing_has_openmp()) {
        return fail(3, "Traditional Jacobi requires libmesh_smoothing built with OpenMP");
    }

    std::string err_msg;
    int status = 0;
    if (method == 0) {
        status = run_mesquite_prcg(nv, x, ne, tri, is_free, scheme, num_threads,
                                   inner_limit, outer_limit, delta, alpha, err_msg);
    } else {
        status = run_mesquite_smart_laplacian(nv, x, ne, tri, is_free, scheme, num_threads,
                                              outer_limit, err_msg);
    }
    if (status != 0) return fail(status, err_msg);
    return 0;
}

}  // extern "C"
