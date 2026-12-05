// C ABI only: no Kratos C++ objects or compiler ABI cross this boundary.
#include "Mesquite_all_headers.hpp"
#include "ElementQM.hpp"
#include "ObjectiveFunctionTemplate.hpp"
#include "SmartLaplacianSmoother.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <sstream>
#include <vector>

using namespace Mesquite;

extern "C"
{
    struct SmoothingResult
    {
        int32_t status; // 0 skipped, 1 accepted, 2 rejected, 3 invalid args, 4 exception, 5 inverted input mesh
        int32_t called;
        int32_t selected;
        int32_t moved;
        double seconds;
    };
    int mesquite_smoothing_abi() { return 7; }
    const char *mesquite_smoothing_version() { return Mesquite::version_string(false); }
}

namespace
{
    constexpr double kTwoSqrt3 = 3.4641016151377545870548926830117447338856105076207612561116139589;

    inline bool tri_metrics_xy(const double *x, int64_t a, int64_t b, int64_t c,
                               double &det, double &q, double *gamma = nullptr)
    {
        const double *p0 = x + 3 * a;
        const double *p1 = x + 3 * b;
        const double *p2 = x + 3 * c;
        const double e01x = p1[0] - p0[0], e01y = p1[1] - p0[1];
        const double e12x = p2[0] - p1[0], e12y = p2[1] - p1[1];
        const double e20x = p0[0] - p2[0], e20y = p0[1] - p2[1];
        det = e01x * (p2[1] - p0[1]) - e01y * (p2[0] - p0[0]);
        const double l0_2 = e01x * e01x + e01y * e01y;
        const double l1_2 = e12x * e12x + e12y * e12y;
        const double l2_2 = e20x * e20x + e20y * e20y;
        const double denom = l0_2 + l1_2 + l2_2;
        if (!std::isfinite(det) || !std::isfinite(denom) || !(denom > 0.0))
        {
            q = 0.0;
            return false;
        }
        q = kTwoSqrt3 * det / denom;
        if (!std::isfinite(q))
            return false;
        if (gamma && det > 0.0)
        {
            const double l0 = std::sqrt(l0_2), l1 = std::sqrt(l1_2), l2 = std::sqrt(l2_2);
            const double area = 0.5 * det;
            *gamma = (l0 * l1 * l2 * (l0 + l1 + l2)) / (16.0 * area * area);
        }
        return true;
    }

    class RegularizedMeanRatio : public ElementQM
    {
        double delta;

        bool element_value(PatchData &patch, size_t handle, double &quality,
                           Vector3D *gradient, MsqError &err)
        {
            const MsqVertex *vertices = patch.get_vertex_array(err);
            if (err)
                return false;
            const size_t *index = patch.element_by_index(handle).get_vertex_index_array();
            const Vector3D u = vertices[index[1]] - vertices[index[0]];
            const Vector3D v = (2.0 * (vertices[index[2]] - vertices[index[0]]) - u) / std::sqrt(3.0);
            const double norm2 = (u % u) + (v % v);
            const double determinant = u[0] * v[1] - u[1] * v[0];
            const double radius = std::hypot(determinant, 2.0 * delta);
            if (!(norm2 > 0) || !std::isfinite(norm2) || !std::isfinite(radius))
            {
                MSQ_SETERR(err)("Undefined regularized mean ratio", MsqError::INVALID_MESH);
                return false;
            }
            // Rationalized negative branch avoids cancellation in d + sqrt(d*d+4*delta*delta).
            const double h = determinant >= 0 ? 0.5 * (determinant + radius)
                                              : 2.0 * delta * delta / (radius - determinant);
            quality = 2.0 * h / norm2;
            if (!std::isfinite(quality))
            {
                MSQ_SETERR(err)("Nonfinite regularized mean ratio", MsqError::INVALID_MESH);
                return false;
            }
            if (gradient)
            {
                // d(q)/dS = q * (cofactor(S)/radius - 2*S/||S||_F^2).
                const Vector3D du = quality * (Vector3D(v[1], -v[0], 0) / radius - 2.0 * u / norm2);
                const Vector3D dv = quality * (Vector3D(-u[1], u[0], 0) / radius - 2.0 * v / norm2);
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

        bool evaluate(PatchData &patch, size_t handle, double &quality, MsqError &err) override
        {
            return element_value(patch, handle, quality, nullptr, err);
        }

        bool evaluate_with_gradient(PatchData &patch, size_t handle, double &quality,
                                    std::vector<size_t> &indices, std::vector<Vector3D> &gradient,
                                    MsqError &err) override
        {
            Vector3D derivatives[3];
            if (!element_value(patch, handle, quality, derivatives, err))
                return false;
            const size_t *index = patch.element_by_index(handle).get_vertex_index_array();
            indices.clear();
            gradient.clear();
            for (size_t j = 0; j < 3; ++j)
                if (index[j] < patch.num_free_vertices())
                {
                    indices.push_back(index[j]);
                    gradient.push_back(derivatives[j]);
                }
            return true;
        }
    };

    // Minimize -softmin(q): F = log(sum(exp(-alpha*q)))/alpha.
    // Mesquite's PR-CG uses CALCULATE evaluations for the existing local/Nash patches.
    class SoftMinObjective : public ObjectiveFunctionTemplate
    {
        double alpha;
        struct Evaluation
        {
            double quality;
            std::vector<size_t> indices;
            std::vector<Vector3D> gradient;
        };

        bool calculate(EvalType type, PatchData &patch, double &value, bool free_only,
                       std::vector<Vector3D> *gradient, MsqError &err)
        {
            if (type != CALCULATE)
            {
                MSQ_SETERR(err)("SoftMinObjective supports local patch evaluation only", MsqError::INVALID_STATE);
                return false;
            }
            QualityMetric *metric = get_quality_metric();
            std::vector<size_t> handles;
            metric->get_evaluations(patch, handles, free_only, err);
            if (err)
                return false;
            if (handles.empty())
            {
                MSQ_SETERR(err)("SoftMinObjective has no element evaluations", MsqError::INVALID_STATE);
                return false;
            }
            std::vector<Evaluation> samples(handles.size());
            double minimum = std::numeric_limits<double>::infinity();
            for (size_t e = 0; e < handles.size(); ++e)
            {
                Evaluation &sample = samples[e];
                const bool valid = gradient
                                       ? metric->evaluate_with_gradient(patch, handles[e], sample.quality, sample.indices, sample.gradient, err)
                                       : metric->evaluate(patch, handles[e], sample.quality, err);
                if (err || !valid)
                    return false;
                minimum = std::min(minimum, sample.quality);
            }
            // Shift by the minimum quality; every exponential is in [0,1].
            double sum = 0;
            for (const Evaluation &sample : samples)
                sum += std::exp(-alpha * (sample.quality - minimum));
            value = -minimum + std::log(sum) / alpha;
            if (gradient)
            {
                gradient->assign(patch.num_free_vertices(), Vector3D(0, 0, 0));
                for (const Evaluation &sample : samples)
                {
                    const double weight = std::exp(-alpha * (sample.quality - minimum)) / sum;
                    for (size_t j = 0; j < sample.indices.size(); ++j)
                        (*gradient)[sample.indices[j]] -= weight * sample.gradient[j];
                }
            }
            return true;
        }

    public:
        SoftMinObjective(QualityMetric *metric, double softmin_alpha)
            : ObjectiveFunctionTemplate(metric), alpha(softmin_alpha) {}
        ObjectiveFunction *clone() const override { return new SoftMinObjective(get_quality_metric(), alpha); }
        void clear() override {}
        bool evaluate(EvalType type, PatchData &patch, double &value, bool free_only, MsqError &err) override
        {
            return calculate(type, patch, value, free_only, nullptr, err);
        }
        bool evaluate_with_gradient(EvalType type, PatchData &patch, double &value,
                                    std::vector<Vector3D> &gradient, MsqError &err) override
        {
            return calculate(type, patch, value, true, &gradient, err);
        }
    };

    std::string error_text(const MsqError &err)
    {
        std::ostringstream text;
        text << err;
        return text.str();
    }

    // Single-pass C++ mesh check for connectivity/finiteness/planarity.
    bool valid_vertices_and_plane(int64_t nv, const double *x)
    {
        if (!x || nv <= 0)
            return false;
        const double plane_z = x[2];
        for (int64_t i = 0; i < nv; ++i)
        {
            if (!std::isfinite(x[3 * i]) || !std::isfinite(x[3 * i + 1]) || !std::isfinite(x[3 * i + 2]) || x[3 * i + 2] != plane_z)
                return false;
        }
        return true;
    }
}

extern "C" int mesquite_measure(int64_t nv, double *x, int64_t ne, const int64_t *tri,
                                double *values, double *mean, double *minimum, double *min_j, double *max_gamma,
                                char *error, uint64_t error_size)
{
    if (!error || !error_size)
        return 3;
    error[0] = 0;
    auto fail = [&](int code, const std::string &message)
    {
        std::snprintf(error, error_size, "%s", message.c_str());
        return code;
    };
    if (!tri || ne <= 0 || !valid_vertices_and_plane(nv, x) || (values && (!mean || !minimum)))
        return fail(3, "Invalid/nonfinite/nonplanar buffers or empty connectivity");

    // Single pass computes min_J, mean_q, min_q, optional per-element q, and optional max_gamma.
    double local_min_j = std::numeric_limits<double>::infinity();
    double local_min_q = std::numeric_limits<double>::infinity();
    double local_sum_q = 0.0;
    double local_max_gamma = 0.0;
    const bool need_q = (mean != nullptr || minimum != nullptr || values != nullptr);

    for (int64_t e = 0; e < ne; ++e)
    {
        const int64_t a = tri[3 * e], b = tri[3 * e + 1], c = tri[3 * e + 2];
        if (a < 0 || a >= nv || b < 0 || b >= nv || c < 0 || c >= nv)
            return fail(3, "Out-of-range triangle connectivity");
        if (!need_q && !max_gamma)
        {
            const double *p0 = x + 3 * a, *p1 = x + 3 * b, *p2 = x + 3 * c;
            const double det = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]);
            if (!std::isfinite(det))
                return fail(3, "Nonfinite signed Jacobian");
            local_min_j = std::min(local_min_j, det);
            continue;
        }
        double det = 0.0, q = 0.0, g = 0.0;
        if (!tri_metrics_xy(x, a, b, c, det, q, max_gamma ? &g : nullptr))
        {
            if (!std::isfinite(det))
                return fail(3, "Nonfinite signed Jacobian");
            local_min_j = std::min(local_min_j, det);
            continue;
        }
        local_min_j = std::min(local_min_j, det);
        if (det > 0.0)
        {
            local_min_q = std::min(local_min_q, q);
            local_sum_q += q;
            if (values)
                values[e] = q;
            if (max_gamma)
                local_max_gamma = std::max(local_max_gamma, g);
        }
    }

    if (min_j)
        *min_j = local_min_j;
    if (max_gamma)
        *max_gamma = local_min_j > 0.0 ? local_max_gamma : std::numeric_limits<double>::infinity();
    if (!(local_min_j > 0.0))
    {
        if (mean)
            *mean = 0.0;
        if (minimum)
            *minimum = 0.0;
        return fail(5, "Mesh has inverted or degenerate elements (min_J <= 0)");
    }
    if (mean)
        *mean = local_sum_q / static_cast<double>(ne);
    if (minimum)
        *minimum = local_min_q;
    return 0;
}

extern "C" int mesquite_smooth(
    int64_t nv, double *x, int64_t ne, const int64_t *tri, const int32_t *boundary,
    int32_t method, double threshold, int64_t budget, int32_t inner_limit, int32_t outer_limit,
    double regularization_delta, double softmin_alpha,
    SmoothingResult *out, char *error, uint64_t error_size)
{
    if (!out || !error || !error_size)
        return 3;
    std::memset(out, 0, sizeof(*out));
    error[0] = 0;
    auto fail = [&](int status, const std::string &msg)
    {
        out->status = status;
        std::snprintf(error, error_size, "%s", msg.c_str());
        return status;
    };
    const bool invalid_method = (method != 0 && method != 1);
    const bool invalid_prcg = (method == 0) && (inner_limit < 1 || !std::isfinite(regularization_delta) || regularization_delta <= 0 || !std::isfinite(softmin_alpha) || softmin_alpha <= 0);
    if (!tri || ne <= 0 || !boundary || !valid_vertices_and_plane(nv, x) || invalid_method || budget < 0 || budget > std::numeric_limits<int32_t>::max() || !std::isfinite(threshold) || threshold < 0 || threshold > 1 || outer_limit < 1 || invalid_prcg)
        return fail(3, "Invalid bridge arguments");

    // 1. Single fast entry pass: validate orientation & collect candidate flags without constructing ArrayMesh/QualityAssessor.
    std::vector<unsigned char> candidate(static_cast<size_t>(nv), 0);
    double min_q = std::numeric_limits<double>::infinity();
    for (int64_t e = 0; e < ne; ++e)
    {
        const int64_t a = tri[3 * e], b = tri[3 * e + 1], c = tri[3 * e + 2];
        if (a < 0 || a >= nv || b < 0 || b >= nv || c < 0 || c >= nv)
            return fail(3, "Out-of-range triangle connectivity");
        double det = 0.0, q = 0.0;
        if (!tri_metrics_xy(x, a, b, c, det, q))
        {
            if (!std::isfinite(det))
                return fail(3, "Nonfinite signed Jacobian");
            return fail(5, "Input mesh has degenerate zero-length triangle");
        }
        if (!(det > 0.0))
            return fail(5, "Input mesh has inverted or degenerate elements");
        if (q < min_q)
            min_q = q;
        if (q < threshold)
        {
            candidate[static_cast<size_t>(a)] = 1;
            candidate[static_cast<size_t>(b)] = 1;
            candidate[static_cast<size_t>(c)] = 1;
        }
    }
    if (min_q >= threshold || budget == 0)
        return 0;

    std::vector<unsigned char> is_free(static_cast<size_t>(nv), 0);
    std::vector<int64_t> free_ids;
    for (int64_t i = 0; i < nv && out->selected < budget; ++i)
    {
        if (candidate[static_cast<size_t>(i)] && !boundary[i])
        {
            is_free[static_cast<size_t>(i)] = 1;
            free_ids.push_back(i);
            ++out->selected;
        }
    }
    if (!out->selected)
        return 0;

    // 2. Build compact active 1-ring submesh containing ONLY triangles incident to free vertices,
    // preserving both ascending vertex order and element order so Gauss-Seidel ElementOnVertex patches
    // produce bit-identical results without constructing a full-mesh ArrayMesh.
    std::vector<unsigned char> in_sub(static_cast<size_t>(nv), 0);
    std::vector<int64_t> active_tris;
    for (int64_t e = 0; e < ne; ++e)
    {
        const int64_t a = tri[3 * e], b = tri[3 * e + 1], c = tri[3 * e + 2];
        if (is_free[static_cast<size_t>(a)] || is_free[static_cast<size_t>(b)] || is_free[static_cast<size_t>(c)])
        {
            active_tris.push_back(e);
            in_sub[static_cast<size_t>(a)] = 1;
            in_sub[static_cast<size_t>(b)] = 1;
            in_sub[static_cast<size_t>(c)] = 1;
        }
    }
    std::vector<int64_t> sub_to_global;
    sub_to_global.reserve(active_tris.size() * 2);
    std::vector<unsigned long> global_to_sub(static_cast<size_t>(nv), 0);
    for (int64_t i = 0; i < nv; ++i)
    {
        if (in_sub[static_cast<size_t>(i)])
        {
            global_to_sub[static_cast<size_t>(i)] = static_cast<unsigned long>(sub_to_global.size());
            sub_to_global.push_back(i);
        }
    }
    const size_t sub_nv = sub_to_global.size();
    const size_t sub_ne = active_tris.size();
    std::vector<double> sub_x(3 * sub_nv);
    std::vector<int> sub_fixed(sub_nv, 1);
    std::vector<size_t> sub_free_slots;
    sub_free_slots.reserve(free_ids.size());
    for (size_t s = 0; s < sub_nv; ++s)
    {
        const int64_t g = sub_to_global[s];
        std::memcpy(&sub_x[3 * s], x + 3 * g, 3 * sizeof(double));
        if (is_free[static_cast<size_t>(g)])
        {
            sub_fixed[s] = 0;
            sub_free_slots.push_back(s);
        }
    }
    std::vector<unsigned long> sub_conn(3 * sub_ne);
    for (size_t k = 0; k < sub_ne; ++k)
    {
        const int64_t e = active_tris[k];
        sub_conn[3 * k] = global_to_sub[static_cast<size_t>(tri[3 * e])];
        sub_conn[3 * k + 1] = global_to_sub[static_cast<size_t>(tri[3 * e + 1])];
        sub_conn[3 * k + 2] = global_to_sub[static_cast<size_t>(tri[3 * e + 2])];
    }

    try
    {
        const double plane_z = x[2];
        ArrayMesh mesh(3, sub_nv, sub_x.data(), sub_fixed.data(), sub_ne, TRIANGLE, sub_conn.data());
        PlanarDomain plane(PlanarDomain::XY, plane_z);
        MeshDomainAssoc assoc(&mesh, &plane);
        MsqError err;
        RegularizedMeanRatio metric(regularization_delta);
        SoftMinObjective objective(&metric, softmin_alpha);
        ConjugateGradient prcg_optimizer(&objective);
        SmartLaplacianSmoother smart_laplacian;
        TerminationCriterion inner, outer;
        outer.add_iteration_limit(outer_limit);
        VertexMover *optimizer = nullptr;
        if (method == 0)
        {
            prcg_optimizer.use_element_on_vertex_patch();
            inner.add_iteration_limit(inner_limit);
            optimizer = &prcg_optimizer;
        }
        else
        {
            inner.add_iteration_limit(1);
            optimizer = &smart_laplacian;
        }
        optimizer->set_inner_termination_criterion(&inner);
        optimizer->set_outer_termination_criterion(&outer);
        InstructionQueue queue;
        queue.set_master_quality_improver(optimizer, err);
        if (err)
            return fail(2, error_text(err));
        const auto start = std::chrono::steady_clock::now();
        out->called = 1;
        try
        {
            queue.run_instructions(&assoc, err);
        }
        catch (...)
        {
            out->seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            throw;
        }
        out->seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

        // 3. Validate ONLY the compact submesh before writing changed free vertices back to x.
        std::string rejection;
        if (err)
            rejection = error_text(err);
        for (size_t s : sub_free_slots)
        {
            if (!std::isfinite(sub_x[3 * s]) || !std::isfinite(sub_x[3 * s + 1]) || !std::isfinite(sub_x[3 * s + 2]))
            {
                rejection = "Optimized coordinates are nonfinite";
                break;
            }
            if (sub_x[3 * s + 2] != plane_z)
            {
                rejection = "Mesquite moved a vertex out of the XY plane";
                break;
            }
        }
        for (size_t k = 0; k < sub_ne && rejection.empty(); ++k)
        {
            double det = 0.0, q = 0.0;
            if (!tri_metrics_xy(sub_x.data(), static_cast<int64_t>(sub_conn[3 * k]), static_cast<int64_t>(sub_conn[3 * k + 1]), static_cast<int64_t>(sub_conn[3 * k + 2]), det, q) || !(det > 0.0))
                rejection = "Post-smoothing local triangle inverted or degenerate";
        }
        if (!rejection.empty())
            return fail(2, rejection);

        for (size_t s : sub_free_slots)
        {
            const int64_t g = sub_to_global[s];
            if (std::memcmp(&sub_x[3 * s], x + 3 * g, 3 * sizeof(double)))
            {
                std::memcpy(x + 3 * g, &sub_x[3 * s], 3 * sizeof(double));
                ++out->moved;
            }
        }
        out->status = 1;
        return 1;
    }
    catch (const std::exception &e)
    {
        return fail(4, e.what());
    }
    catch (...)
    {
        return fail(4, "Unknown native exception");
    }
}
