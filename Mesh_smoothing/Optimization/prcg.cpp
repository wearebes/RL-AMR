// Part 1: Original Mesquite 2.3.0 PR-CG with Regularized Mean Ratio + 1-ring Soft-Min objective.
#include "Mesquite_all_headers.hpp"
#include "ElementQM.hpp"
#include "ObjectiveFunctionTemplate.hpp"
#include "submesh.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

using namespace Mesquite;

namespace {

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
            gradient->assign(patch.num_free_vertices(), Vector3D(0.0, 0.0, 0.0));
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

std::string msq_err_text(const MsqError& err) {
    std::ostringstream ss;
    ss << err;
    return ss.str();
}

}  // namespace

int run_mesquite_prcg(int64_t nv, double* x, int64_t ne, const int64_t* tri,
                      const unsigned char* is_free, int32_t inner_limit, int32_t outer_limit,
                      double delta, double alpha, std::string& err_msg) {
    if (inner_limit < 1 || !std::isfinite(delta) || delta <= 0.0 ||
        !std::isfinite(alpha) || alpha <= 0.0) {
        err_msg = "PR-CG requires inner_limit >= 1, delta > 0, alpha > 0";
        return 3;
    }

    mesh_smoothing::ActiveSubmesh sub;
    if (!mesh_smoothing::build_active_submesh(nv, x, ne, tri, is_free, sub)) return 0;

    try {
        const double plane_z = x[2];
        ArrayMesh mesh(3, sub.num_vertices(), sub.x.data(), sub.fixed.data(),
                       sub.num_elements(), TRIANGLE, sub.conn.data());
        PlanarDomain plane(PlanarDomain::XY, plane_z);
        MeshDomainAssoc assoc(&mesh, &plane);
        MsqError err;

        RegularizedMeanRatio metric(delta);
        SoftMinObjective objective(&metric, alpha);
        ConjugateGradient prcg(&objective);
        prcg.use_element_on_vertex_patch();

        TerminationCriterion inner, outer;
        inner.add_iteration_limit(inner_limit);
        outer.add_iteration_limit(outer_limit);
        prcg.set_inner_termination_criterion(&inner);
        prcg.set_outer_termination_criterion(&outer);

        InstructionQueue queue;
        queue.set_master_quality_improver(&prcg, err);
        if (err) {
            err_msg = msq_err_text(err);
            return 4;
        }
        queue.run_instructions(&assoc, err);
        if (err) {
            err_msg = msq_err_text(err);
            return 4;
        }

        if (!mesh_smoothing::commit_active_submesh(sub, x)) {
            err_msg = "PR-CG produced nonfinite coordinates";
            return 4;
        }
        return 0;
    } catch (const std::exception& e) {
        err_msg = e.what();
        return 4;
    } catch (...) {
        err_msg = "Unknown exception in run_mesquite_prcg";
        return 4;
    }
}
