// scanner.cpp - see scanner.hpp for the design notes.

#include "scanner.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace kinect {

namespace {

// Packs three voxel coordinates (offset to keep them non-negative) into a
// 63-bit key with 21-bit fields: (x + 2^20) needs 21 bits, so a 20-bit field
// would carry into the neighbour and corrupt the key. Voxel coords beyond
// +/-1e6 mm are not representable - far outside any scanning volume.
inline uint64_t makeKey(int x, int y, int z) {
    const uint64_t ox = 1ull << 20;
    return ((uint64_t)(x + (int)ox) << 42) |
           ((uint64_t)(y + (int)ox) << 21) |
            (uint64_t)(z + (int)ox);
}

inline void unpackKey(uint64_t key, int& x, int& y, int& z) {
    const int ox = 1 << 20;
    const uint64_t mask = (1ull << 21) - 1;
    x = (int)(key >> 42) - ox;
    y = (int)((key >> 21) & mask) - ox;
    z = (int)(key & mask) - ox;
}

// Rotation from a unit quaternion (w,x,y,z), row-major 3x3.
inline void quatToRot(const double q[4], double R[9]) {
    const double w = q[0], x = q[1], y = q[2], z = q[3];
    R[0] = 1 - 2 * (y * y + z * z); R[1] = 2 * (x * y - w * z);     R[2] = 2 * (x * z + w * y);
    R[3] = 2 * (x * y + w * z);     R[4] = 1 - 2 * (x * x + z * z); R[5] = 2 * (y * z - w * x);
    R[6] = 2 * (x * z - w * y);     R[7] = 2 * (y * z + w * x);     R[8] = 1 - 2 * (x * x + y * y);
}

} // namespace

uint64_t ObjectScanner::voxelKey(int x, int y, int z) {
    return makeKey(x, y, z);
}

std::vector<ObjectScanner::Voxel> ObjectScanner::voxels() const {
    std::vector<Voxel> out;
    out.reserve(occupied_.size());
    for (const auto& kv : occupied_) {
        Voxel v;
        unpackKey(kv.first, v.x, v.y, v.z);
        if (kv.second.n > 0) {
            v.r = (uint8_t)(kv.second.sr / kv.second.n);
            v.g = (uint8_t)(kv.second.sg / kv.second.n);
            v.b = (uint8_t)(kv.second.sb / kv.second.n);
            v.hasColor = true;
        } else {
            v.r = v.g = v.b = 128;
            v.hasColor = false;
        }
        out.push_back(v);
    }
    return out;
}

void ObjectScanner::reset() {
    worldPts_.clear();
    alignGrid_.clear();
    occupied_.clear();
    clearMotionPrior();
}

void ObjectScanner::addMotionPrior(const double R[9]) {
    // Compose: A_new = R * A (the rotation acts on the accumulated frame).
    if (!motionComp_) return;
    double A[9];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            A[i * 3 + j] = R[i * 3] * prior_[j] + R[i * 3 + 1] * prior_[3 + j] +
                           R[i * 3 + 2] * prior_[6 + j];
    std::memcpy(prior_, A, sizeof(prior_));
    hasPrior_ = true;
}

void ObjectScanner::clearMotionPrior() {
    for (int i = 0; i < 9; ++i) prior_[i] = (i % 4 == 0) ? 1.0 : 0.0;
    hasPrior_ = false;
}

float ObjectScanner::motionPriorDeg() const {
    if (!hasPrior_) return 0.0f;
    // Angle of the composed rotation: trace(R) = 1 + 2 cos(angle).
    const double tr = prior_[0] + prior_[4] + prior_[8];
    const double c = (tr - 1.0) / 2.0;
    return (float)(std::acos(std::max(-1.0, std::min(1.0, c))) * 57.29578);
}

void ObjectScanner::setCaptureArea(const CaptureArea& a) {
    area_ = a;
    area_.x0 = std::max(0, std::min(a.x0, 639));
    area_.y0 = std::max(0, std::min(a.y0, 479));
    area_.x1 = std::max(0, std::min(a.x1, 639));
    area_.y1 = std::max(0, std::min(a.y1, 479));
    if (area_.x1 < area_.x0) std::swap(area_.x0, area_.x1);
    if (area_.y1 < area_.y0) std::swap(area_.y0, area_.y1);
    hasArea_ = true;
}

void ObjectScanner::clearCaptureArea() { hasArea_ = false; }

namespace {
// Edge-aware 3x3 smoothing (Kinect_Smoothing style): each valid pixel is
// replaced by the mean of itself and valid 8-neighbours whose depth is within
// kSmoothDelta of it, so speckle goes away but object edges stay sharp.
constexpr uint16_t kSmoothDelta = 60;   // mm
void smoothDepthFrame(const uint16_t* src, std::vector<uint16_t>& dst) {
    dst.assign(640 * 480, 0);
    for (int v = 0; v < 480; ++v) {
        for (int u = 0; u < 640; ++u) {
            const uint16_t c = src[v * 640 + u];
            if (c < 250 || c > 4000) { dst[v * 640 + u] = c; continue; }
            uint32_t sum = c;
            int n = 1;
            for (int dv = -1; dv <= 1; ++dv) {
                const int vv = v + dv;
                if (vv < 0 || vv >= 480) continue;
                for (int du = -1; du <= 1; ++du) {
                    if (du == 0 && dv == 0) continue;
                    const int uu = u + du;
                    if (uu < 0 || uu >= 640) continue;
                    const uint16_t nb = src[vv * 640 + uu];
                    if (nb < 250 || nb > 4000) continue;
                    const int diff = (int)nb - (int)c;
                    if (diff < -(int)kSmoothDelta || diff > (int)kSmoothDelta) continue;
                    sum += nb;
                    ++n;
                }
            }
            dst[v * 640 + u] = (uint16_t)(sum / n);
        }
    }
}
} // namespace

void ObjectScanner::insertVoxel(const Pt& p, float voxelMm,
                                const uint8_t* rgb, int /*u*/, int /*v*/) {
    const int vx = (int)std::lround(p.x * 1000.0f / voxelMm);
    const int vy = (int)std::lround(p.y * 1000.0f / voxelMm);
    const int vz = (int)std::lround(p.z * 1000.0f / voxelMm);
    VoxelRec& rec = occupied_[makeKey(vx, vy, vz)];
    if (rgb && rec.n < 64) {   // rgb points at the source pixel; average up
        rec.sr += rgb[0];      // to 64 colour samples per voxel
        rec.sg += rgb[1];
        rec.sb += rgb[2];
        ++rec.n;
    }
}

bool ObjectScanner::addFrame(const uint16_t* depthMM, const uint8_t* rgb24) {
    // Optional edge-aware pre-smoothing (see smoothDepthFrame).
    std::vector<uint16_t> smoothed;
    const uint16_t* frame = depthMM;
    if (smoothDepth_) {
        smoothDepthFrame(depthMM, smoothed);
        frame = smoothed.data();
    }

    // Project every second pixel inside the capture area into camera-frame
    // points (meters). With no area set, that is the full frame.
    const int uMin = hasArea_ ? area_.x0 : 0;
    const int uMax = hasArea_ ? area_.x1 : 639;
    const int vMin = hasArea_ ? area_.y0 : 0;
    const int vMax = hasArea_ ? area_.y1 : 479;
    std::vector<Pt> pts;
    std::vector<uint32_t> pix;   // parallel: source pixel index (v * 640 + u)
    pts.reserve(20000);
    pix.reserve(20000);
    for (int v = vMin - (vMin % 2); v <= vMax; v += 2) {
        for (int u = uMin - (uMin % 2); u <= uMax; u += 2) {
            const uint32_t mm = frame[v * 640 + u];
            if (mm < 250 || mm > 3500) continue;  // no return / out of range
            const float z = mm / 1000.0f;
            pts.push_back(Pt{ (u - kCx) * z / kFx,
                              (v - kCy) * z / kFy, z });
            pix.push_back((uint32_t)(v * 640 + u));
        }
    }
    if (pts.size() < 400) return false;  // not enough surface in view

    // Align to the accumulated model. When motion compensation is on and the
    // accelerometer reports device rotation since the last fused frame, seed
    // ICP with the inverse of that rotation (the seeded-ICP idea from
    // ilia-glushchenko/Kinect-3D-Scanner): hand motion is pre-compensated and
    // ICP only refines the residual.
    double R0[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    if (motionComp_ && hasPrior_ && !worldPts_.empty()) {
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                R0[i * 3 + j] = prior_[j * 3 + i];   // prior^T
    }
    hasPrior_ = false;   // consumed by this frame either way
    float R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    float t[3] = {0, 0, 0};
    if (!worldPts_.empty() && !alignIcp(pts, R0, R, t)) {
        return false;  // device moved too fast / scene changed: skip frame
    }

    // Fuse: insert into the occupancy grid and (capped) into the alignment
    // target cloud + its acceleration grid. Each point's source pixel (u,v) is
    // recovered below so the registered RGB frame can be averaged into the
    // voxel's colour (VoxelHashing-style coloured fusion).
    const size_t cap = 1500000;
    for (size_t i = 0; i < pts.size(); ++i) {
        const Pt& p = pts[i];
        const Pt q{ R[0] * p.x + R[1] * p.y + R[2] * p.z + t[0],
                    R[3] * p.x + R[4] * p.y + R[5] * p.z + t[1],
                    R[6] * p.x + R[7] * p.y + R[8] * p.z + t[2] };
        // Colour sample from the registered RGB frame at the source pixel.
        const uint32_t pidx = pix[i];
        const uint8_t* pixRgb =
            (rgb24 && pidx < 640u * 480u) ? rgb24 + (size_t)pidx * 3 : nullptr;
        insertVoxel(q, kFusionVoxelMm, pixRgb,
                    (int)(pidx % 640), (int)(pidx / 640));
        if (worldPts_.size() < cap) {
            const uint64_t key = makeKey(
                (int)std::lround(q.x * 1000.0f / kAlignVoxelMm),
                (int)std::lround(q.y * 1000.0f / kAlignVoxelMm),
                (int)std::lround(q.z * 1000.0f / kAlignVoxelMm));
            if (alignGrid_.find(key) == alignGrid_.end()) {
                alignGrid_.emplace(key, (uint32_t)worldPts_.size());
                worldPts_.push_back(q);
            }
        }
    }
    return true;
}

bool ObjectScanner::alignIcp(const std::vector<Pt>& pts, const double R0[9],
                             float R[9], float t[3]) const {
    // Subsample the source cloud for speed.
    std::vector<Pt> src;
    src.reserve(pts.size() / 4 + 1);
    for (size_t i = 0; i < pts.size(); i += 4) src.push_back(pts[i]);
    if (src.size() > 8000) {
        std::vector<Pt> s2;
        const size_t step = src.size() / 8000 + 1;
        for (size_t i = 0; i < src.size(); i += step) s2.push_back(src[i]);
        src.swap(s2);
    }

    // Current estimate: start at the seeded prior (accelerometer motion
    // compensation) or identity, refine over iterations.
    double cR[9];
    std::memcpy(cR, R0, sizeof(cR));
    double cT[3] = {0, 0, 0};
    const double maxDist = 0.05;  // 5 cm correspondence gate

    for (int iter = 0; iter < 8; ++iter) {
        // Transform source into the world frame with the current estimate.
        std::vector<Pt> sp(src.size());
        for (size_t i = 0; i < src.size(); ++i) {
            const Pt& p = src[i];
            sp[i] = Pt{ (float)(cR[0] * p.x + cR[1] * p.y + cR[2] * p.z + cT[0]),
                        (float)(cR[3] * p.x + cR[4] * p.y + cR[5] * p.z + cT[1]),
                        (float)(cR[6] * p.x + cR[7] * p.y + cR[8] * p.z + cT[2]) };
        }

        // Find nearest model point per source point via the hash grid.
        std::vector<std::pair<Pt, Pt>> pairs;
        pairs.reserve(sp.size());
        for (const Pt& s : sp) {
            const int cx = (int)std::floor(s.x * 1000.0f / kAlignVoxelMm);
            const int cy = (int)std::floor(s.y * 1000.0f / kAlignVoxelMm);
            const int cz = (int)std::floor(s.z * 1000.0f / kAlignVoxelMm);
            int bestIdx = -1;
            double bestD2 = maxDist * maxDist;
            // Search an expanding neighborhood; stop early once a close hit
            // is found in the innermost ring.
            for (int rad = 1; rad <= 3 && bestIdx < 0; ++rad) {
                for (int dz = -rad; dz <= rad; ++dz)
                for (int dy = -rad; dy <= rad; ++dy)
                for (int dx = -rad; dx <= rad; ++dx) {
                    auto it = alignGrid_.find(makeKey(cx + dx, cy + dy, cz + dz));
                    if (it == alignGrid_.end()) continue;
                    const Pt& m = worldPts_[it->second];
                    const double ddx = m.x - s.x, ddy = m.y - s.y, ddz = m.z - s.z;
                    const double d2 = ddx * ddx + ddy * ddy + ddz * ddz;
                    if (d2 < bestD2) { bestD2 = d2; bestIdx = (int)it->second; }
                }
            }
            if (bestIdx >= 0) pairs.emplace_back(s, worldPts_[bestIdx]);
        }
        if (pairs.size() < 150) return false;  // poor overlap

        // Kabsch via the quaternion ("quad") method: maximize sum t.(R s).
        double msx = 0, msy = 0, msz = 0, mtx = 0, mty = 0, mtz = 0;
        for (const auto& pr : pairs) {
            msx += pr.first.x; msy += pr.first.y; msz += pr.first.z;
            mtx += pr.second.x; mty += pr.second.y; mtz += pr.second.z;
        }
        const double n = (double)pairs.size();
        msx /= n; msy /= n; msz /= n;
        mtx /= n; mty /= n; mtz /= n;

        double H[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
        for (const auto& pr : pairs) {
            const double sx = pr.first.x - msx, sy = pr.first.y - msy, sz = pr.first.z - msz;
            const double tx = pr.second.x - mtx, ty = pr.second.y - mty, tz = pr.second.z - mtz;
            H[0][0] += tx * sx; H[0][1] += tx * sy; H[0][2] += tx * sz;
            H[1][0] += ty * sx; H[1][1] += ty * sy; H[1][2] += ty * sz;
            H[2][0] += tz * sx; H[2][1] += tz * sy; H[2][2] += tz * sz;
        }

        // Symmetric 4x4 whose principal eigenvector is the optimal quaternion.
        // (Convention verified numerically: H = sum target * source^T.)
        double M[4][4] = {
            { H[0][0] + H[1][1] + H[2][2],  H[0][1] - H[1][0],  H[0][2] - H[2][0],  H[1][0] + H[0][1] * 0 + H[0][1] - H[0][1] + H[1][0] - H[1][0] + H[1][0] },
            { 0, 0, 0, 0 }, { 0, 0, 0, 0 }, { 0, 0, 0, 0 } };
        // Fill the rest explicitly (kept verbose for clarity/symmetry):
        M[0][0] = H[0][0] + H[1][1] + H[2][2];
        M[0][1] = H[1][2] - H[2][1];
        M[0][2] = H[2][0] - H[0][2];
        M[0][3] = H[0][1] - H[1][0];
        M[1][1] = H[0][0] - H[1][1] - H[2][2];
        M[1][2] = H[0][1] + H[1][0];
        M[1][3] = H[0][2] + H[2][0];
        M[2][2] = -H[0][0] + H[1][1] - H[2][2];
        M[2][3] = H[1][2] + H[2][1];
        M[3][3] = -H[0][0] - H[1][1] + H[2][2];
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < i; ++j) M[i][j] = M[j][i];

        // Power iteration for the dominant eigenvector.
        double q[4] = {1, 0, 0, 0};
        for (int it2 = 0; it2 < 40; ++it2) {
            double nq[4] = {0, 0, 0, 0};
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j) nq[i] += M[i][j] * q[j];
            double norm = 0;
            for (int i = 0; i < 4; ++i) norm += nq[i] * nq[i];
            norm = std::sqrt(norm);
            if (norm < 1e-12) break;
            for (int i = 0; i < 4; ++i) q[i] = nq[i] / norm;
        }
        double dR[9];
        quatToRot(q, dR);
        const double dT[3] = { mtx - (dR[0] * msx + dR[1] * msy + dR[2] * msz),
                               mty - (dR[3] * msx + dR[4] * msy + dR[5] * msz),
                               mtz - (dR[6] * msx + dR[7] * msy + dR[8] * msz) };

        // Compose into the running estimate.
        double nR[9], nT[3];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                nR[i * 3 + j] = dR[i * 3] * cR[j] + dR[i * 3 + 1] * cR[3 + j] + dR[i * 3 + 2] * cR[6 + j];
        for (int i = 0; i < 3; ++i)
            nT[i] = dR[i * 3] * cT[0] + dR[i * 3 + 1] * cT[1] + dR[i * 3 + 2] * cT[2] + dT[i];
        std::memcpy(cR, nR, sizeof(cR));
        std::memcpy(cT, nT, sizeof(cT));

        const double shift = std::fabs(dT[0]) + std::fabs(dT[1]) + std::fabs(dT[2]);
        if (shift < 0.0005) break;  // converged
    }

    for (int i = 0; i < 9; ++i) R[i] = (float)cR[i];
    for (int i = 0; i < 3; ++i) t[i] = (float)cT[i];
    return true;
}

// ---------------------------------------------------------------- meshing

bool ObjectScanner::meshVoxels(const std::unordered_map<uint64_t, VoxelRec>& occupied,
                               Mesh& out, std::string* err) {
    if (occupied.empty()) {
        if (err) *err = "model is empty - nothing was scanned";
        return false;
    }

    // Bounding box of occupied voxels. The corner grid is padded with one
    // empty voxel on every side: this guarantees that every sign-changing
    // edge has four neighbouring cells, so no degenerate quads or holes
    // appear where the surface touches the bounding box.
    int x0 = INT32_MAX, y0 = INT32_MAX, z0 = INT32_MAX;
    int x1 = INT32_MIN, y1 = INT32_MIN, z1 = INT32_MIN;
    for (const auto& kv : occupied) {
        int x, y, z;
        unpackKey(kv.first, x, y, z);
        x0 = std::min(x0, x); y0 = std::min(y0, y); z0 = std::min(z0, z);
        x1 = std::max(x1, x); y1 = std::max(y1, y); z1 = std::max(z1, z);
    }
    const int nx = x1 - x0 + 1, ny = y1 - y0 + 1, nz = z1 - z0 + 1;
    if ((double)nx * ny * nz > 64.0e6) {  // ~64M voxels cap (~256 MB)
        if (err) *err = "model too large for meshing";
        return false;
    }

    // Corner grid padded by one voxel: corner (i,j,k) = occupancy of voxel
    // (x0-1+i, y0-1+j, z0-1+k). Cells: nx+1 per axis.
    const int cx = nx + 2, cy = ny + 2, cz = nz + 2;
    std::vector<uint8_t> corner((size_t)cx * cy * cz, 0);
    auto cIdx = [&](int i, int j, int k) {
        return (size_t)(i * cy * cz + j * cz + k);
    };
    for (const auto& kv : occupied) {
        int x, y, z;
        unpackKey(kv.first, x, y, z);
        corner[cIdx(x - x0 + 1, y - y0 + 1, z - z0 + 1)] = 1;
    }

    // The 12 cube edges as corner-offset pairs. Corner offset c encodes
    // (dx,dy,dz) as dx*4 + dy*2 + dz.
    static const int kEdges[12][2] = {
        {0, 1}, {2, 3}, {4, 5}, {6, 7},          // along x
        {0, 2}, {1, 3}, {4, 6}, {5, 7},          // along y
        {0, 4}, {1, 5}, {2, 6}, {3, 7},          // along z
    };
    // Corner offset -> (dx,dy,dz).
    auto offDelta = [](int c, int& dx, int& dy, int& dz) {
        dx = (c >> 2) & 1; dy = (c >> 1) & 1; dz = c & 1;
    };

    // Vertices: one per cell whose 8 corners are not all equal, placed at the
    // average of the zero-crossing points on the cell's edges.
    const int ncx = nx + 1, ncy = ny + 1, ncz = nz + 1;  // cells per axis
    std::vector<int> vertIdx((size_t)ncx * ncy * ncz, -1);
    auto cellIdx = [&](int i, int j, int k) {
        return (size_t)(i * ncy * ncz + j * ncz + k);
    };
    for (int i = 0; i < ncx; ++i)
    for (int j = 0; j < ncy; ++j)
    for (int k = 0; k < ncz; ++k) {
        uint8_t cv[8];
        bool allSame = true;
        for (int c = 0; c < 8; ++c) {
            int dx, dy, dz;
            offDelta(c, dx, dy, dz);
            cv[c] = corner[cIdx(i + dx, j + dy, k + dz)];
            if (c > 0 && cv[c] != cv[0]) allSame = false;
        }
        if (allSame) continue;

        double sx = 0, sy = 0, sz = 0;
        int cnt = 0;
        for (const auto& e : kEdges) {
            if (cv[e[0]] == cv[e[1]]) continue;
            int d0x, d0y, d0z, d1x, d1y, d1z;
            offDelta(e[0], d0x, d0y, d0z);
            offDelta(e[1], d1x, d1y, d1z);
            // Values are 0/1, so the crossing is exactly at the midpoint.
            sx += i + 0.5 * (d0x + d1x);
            sy += j + 0.5 * (d0y + d1y);
            sz += k + 0.5 * (d0z + d1z);
            ++cnt;
        }
        if (cnt == 0) continue;
        vertIdx[cellIdx(i, j, k)] = (int)out.verts.size();
        out.verts.push_back(Pt{ (float)((x0 - 1 + sx / cnt) * kFusionVoxelMm / 1000.0f),
                                (float)((y0 - 1 + sy / cnt) * kFusionVoxelMm / 1000.0f),
                                (float)((z0 - 1 + sz / cnt) * kFusionVoxelMm / 1000.0f) });
    }

    // Quads: one per sign-changing grid edge, using the four cells that share
    // it. Winding is chosen so triangle normals point from solid to empty.
    auto quad = [&](int a, int b, int c, int d) {
        if (a < 0 || b < 0 || c < 0 || d < 0) return;
        out.tris.push_back((uint32_t)a); out.tris.push_back((uint32_t)b); out.tris.push_back((uint32_t)c);
        out.tris.push_back((uint32_t)a); out.tris.push_back((uint32_t)c); out.tris.push_back((uint32_t)d);
    };
    // The padded corner grid guarantees all four cells around any
    // sign-changing edge exist, so no boundary guards are needed (quad()
    // still skips -1 defensively).
    for (int i = 0; i <= nx; ++i)
    for (int j = 0; j <= ny + 1; ++j)
    for (int k = 0; k <= nz + 1; ++k) {
        const uint8_t v0 = corner[cIdx(i, j, k)];
        // Edge along +x: (i,j,k)-(i+1,j,k). Cells around it, in ring order:
        // (i, j-1, k-1), (i, j-1, k), (i, j, k), (i, j, k-1).
        {
            const uint8_t v1 = corner[cIdx(i + 1, j, k)];
            if (v0 != v1) {
                const int a = vertIdx[cellIdx(i, j - 1, k - 1)];
                const int b = vertIdx[cellIdx(i, j - 1, k)];
                const int c = vertIdx[cellIdx(i, j, k)];
                const int d = vertIdx[cellIdx(i, j, k - 1)];
                if (v0 == 1) quad(a, d, c, b); else quad(a, b, c, d);
            }
        }
        // Edge along +y: (i,j,k)-(i,j+1,k).
        {
            const uint8_t v1 = corner[cIdx(i, j + 1, k)];
            if (v0 != v1) {
                const int a = vertIdx[cellIdx(i - 1, j, k - 1)];
                const int b = vertIdx[cellIdx(i - 1, j, k)];
                const int c = vertIdx[cellIdx(i, j, k)];
                const int d = vertIdx[cellIdx(i, j, k - 1)];
                if (v0 == 1) quad(a, b, c, d); else quad(a, d, c, b);
            }
        }
        // Edge along +z: (i,j,k)-(i,j,k+1).
        {
            const uint8_t v1 = corner[cIdx(i, j, k + 1)];
            if (v0 != v1) {
                const int a = vertIdx[cellIdx(i - 1, j - 1, k)];
                const int b = vertIdx[cellIdx(i - 1, j, k)];
                const int c = vertIdx[cellIdx(i, j, k)];
                const int d = vertIdx[cellIdx(i, j - 1, k)];
                if (v0 == 1) quad(a, d, c, b); else quad(a, b, c, d);
            }
        }
    }

    if (out.tris.empty()) {
        if (err) *err = "meshing produced no triangles";
        return false;
    }
    return true;
}

long ObjectScanner::exportStl(const std::string& path, std::string* err) {
    Mesh mesh;
    if (!meshVoxels(occupied_, mesh, err)) return -1;

    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) {
        if (err) *err = "cannot open " + path;
        return -1;
    }

    // Binary STL: 80-byte header, uint32 count, then 50 bytes per triangle.
    static const char header[] = "kinect-app binary STL (surface nets mesh)";
    char hdr[80];
    std::memset(hdr, 0, sizeof(hdr));
    std::memcpy(hdr, header, sizeof(header) - 1);
    std::fwrite(hdr, 1, sizeof(hdr), f);
    const uint32_t nTri = (uint32_t)(mesh.tris.size() / 3);
    std::fwrite(&nTri, sizeof(nTri), 1, f);

    std::vector<char> tri(50);
    for (size_t i = 0; i < mesh.tris.size(); i += 3) {
        const Pt& a = mesh.verts[mesh.tris[i]];
        const Pt& b = mesh.verts[mesh.tris[i + 1]];
        const Pt& c = mesh.verts[mesh.tris[i + 2]];
        double ux = b.x - a.x, uy = b.y - a.y, uz = b.z - a.z;
        double vx = c.x - a.x, vy = c.y - a.y, vz = c.z - a.z;
        double nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
        const double len = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (len > 1e-12) { nx /= len; ny /= len; nz /= len; }
        float buf[12];
        buf[0] = (float)nx;  buf[1] = (float)ny;  buf[2] = (float)nz;
        buf[3] = a.x; buf[4] = a.y; buf[5] = a.z;
        buf[6] = b.x; buf[7] = b.y; buf[8] = b.z;
        buf[9] = c.x; buf[10] = c.y; buf[11] = c.z;
        std::memcpy(tri.data(), buf, sizeof(buf));
        const uint16_t attr = 0;
        std::memcpy(tri.data() + 48, &attr, sizeof(attr));
        std::fwrite(tri.data(), 1, 50, f);
    }
    std::fclose(f);
    return (long)(mesh.tris.size() / 3);
}

long ObjectScanner::exportPly(const std::string& path, std::string* err) {
    Mesh mesh;
    if (!meshVoxels(occupied_, mesh, err)) return -1;

    // Per-vertex colour: average the coloured voxels within one voxel of the
    // vertex position (grey when no colour data was captured).
    auto vertexColor = [&](const Pt& p, uint8_t& r, uint8_t& g, uint8_t& b) {
        const int vx = (int)std::floor(p.x * 1000.0f / kFusionVoxelMm);
        const int vy = (int)std::floor(p.y * 1000.0f / kFusionVoxelMm);
        const int vz = (int)std::floor(p.z * 1000.0f / kFusionVoxelMm);
        uint32_t sr = 0, sg = 0, sb = 0, n = 0;
        for (int dz = -1; dz <= 1; ++dz)
        for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) {
            auto it = occupied_.find(makeKey(vx + dx, vy + dy, vz + dz));
            if (it == occupied_.end() || it->second.n == 0) continue;
            sr += it->second.sr; sg += it->second.sg; sb += it->second.sb;
            n  += it->second.n;
        }
        if (n == 0) { r = g = b = 160; return; }
        r = (uint8_t)(sr / n); g = (uint8_t)(sg / n); b = (uint8_t)(sb / n);
    };

    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) {
        if (err) *err = "cannot open " + path;
        return -1;
    }
    const uint32_t nVert = (uint32_t)mesh.verts.size();
    const uint32_t nTri  = (uint32_t)(mesh.tris.size() / 3);
    std::string hdr = "ply\nformat binary_little_endian 1.0\n";
    hdr += "comment kinect-app surface-nets mesh with voxel colour\n";
    hdr += "element vertex " + std::to_string(nVert) + "\n";
    hdr += "property float x\nproperty float y\nproperty float z\n";
    hdr += "property uchar red\nproperty uchar green\nproperty uchar blue\n";
    hdr += "element face " + std::to_string(nTri) + "\n";
    hdr += "property list uchar int vertex_indices\nend_header\n";
    std::fwrite(hdr.data(), 1, hdr.size(), f);

    std::vector<uint8_t> rec;
    for (const Pt& p : mesh.verts) {
        uint8_t r, g, b;
        vertexColor(p, r, g, b);
        rec.resize(15);
        float v3[3] = { p.x, p.y, p.z };
        std::memcpy(rec.data(), v3, sizeof(v3));
        rec[12] = r; rec[13] = g; rec[14] = b;
        std::fwrite(rec.data(), 1, rec.size(), f);
    }
    for (size_t i = 0; i < mesh.tris.size(); i += 3) {
        const uint8_t cnt = 3;
        const int32_t idx[3] = { (int32_t)mesh.tris[i],
                                 (int32_t)mesh.tris[i + 1],
                                 (int32_t)mesh.tris[i + 2] };
        std::fwrite(&cnt, 1, 1, f);
        std::fwrite(idx, sizeof(idx), 1, f);
    }
    std::fclose(f);
    return (long)nTri;
}

} // namespace kinect
