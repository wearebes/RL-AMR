#pragma once

#include <algorithm>
#include <cmath>
#include <limits>

inline bool quad_quality_xy(const double* const points[4], double& det_min, double& q_min) {
    det_min = q_min = std::numeric_limits<double>::infinity();
    for (int i = 0; i < 4; ++i) {
        const auto* p = points[i];
        const auto* next = points[(i + 1) % 4];
        const auto* prev = points[(i + 3) % 4];
        const double ux = next[0] - p[0], uy = next[1] - p[1];
        const double vx = prev[0] - p[0], vy = prev[1] - p[1];
        const double det = ux * vy - uy * vx;
        const double norm2 = (ux * ux + uy * uy) + (vx * vx + vy * vy);
        if (!std::isfinite(det) || !std::isfinite(norm2)) return false;
        det_min = std::min(det_min, det);
        q_min = std::min(q_min, norm2 > 0.0 ? 2.0 * det / norm2 : -1.0);
    }
    return true;
}
