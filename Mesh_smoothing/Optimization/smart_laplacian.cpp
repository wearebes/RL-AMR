// Part 2: Original Mesquite 2.3.0 SmartLaplacianSmoother wrapper.
#include "Mesquite_all_headers.hpp"
#include "SmartLaplacianSmoother.hpp"
#include "submesh.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <sstream>
#include <string>
#include <vector>

using namespace Mesquite;

namespace {

std::string msq_err_text(const MsqError& err) {
    std::ostringstream ss;
    ss << err;
    return ss.str();
}

}  // namespace

int run_mesquite_smart_laplacian(int64_t nv, double* x, int64_t ne, const int64_t* tri,
                                 const unsigned char* is_free, int32_t outer_limit,
                                 std::string& err_msg) {
    mesh_smoothing::ActiveSubmesh sub;
    if (!mesh_smoothing::build_active_submesh(nv, x, ne, tri, is_free, sub)) return 0;

    try {
        const double plane_z = x[2];
        ArrayMesh mesh(3, sub.num_vertices(), sub.x.data(), sub.fixed.data(),
                       sub.num_elements(), TRIANGLE, sub.conn.data());
        PlanarDomain plane(PlanarDomain::XY, plane_z);
        MeshDomainAssoc assoc(&mesh, &plane);
        MsqError err;

        SmartLaplacianSmoother smoother;
        TerminationCriterion inner, outer;
        inner.add_iteration_limit(1);
        outer.add_iteration_limit(outer_limit);
        smoother.set_inner_termination_criterion(&inner);
        smoother.set_outer_termination_criterion(&outer);

        InstructionQueue queue;
        queue.set_master_quality_improver(&smoother, err);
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
            err_msg = "SmartLaplacian produced nonfinite coordinates";
            return 4;
        }
        return 0;
    } catch (const std::exception& e) {
        err_msg = e.what();
        return 4;
    } catch (...) {
        err_msg = "Unknown exception in run_mesquite_smart_laplacian";
        return 4;
    }
}
