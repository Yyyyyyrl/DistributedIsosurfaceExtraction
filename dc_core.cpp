#include "dc_core.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>

namespace dc {
namespace {

constexpr double kIso = 0.0;
constexpr double kQefRegularization = 1e-8;

constexpr std::array<std::array<int, 3>, 8> kCornerOffsets{{
    {{0, 0, 0}},
    {{1, 0, 0}},
    {{0, 1, 0}},
    {{1, 1, 0}},
    {{0, 0, 1}},
    {{1, 0, 1}},
    {{0, 1, 1}},
    {{1, 1, 1}},
}};

constexpr std::array<std::array<int, 2>, 12> kCellEdges{{
    {{0, 1}}, {{2, 3}}, {{4, 5}}, {{6, 7}},
    {{0, 2}}, {{1, 3}}, {{4, 6}}, {{5, 7}},
    {{0, 4}}, {{1, 5}}, {{2, 6}}, {{3, 7}},
}};

bool signChanged(double a, double b) {
    return (a < kIso && b >= kIso) || (a >= kIso && b < kIso);
}

double clamp01(double x) {
    return std::max(0.0, std::min(1.0, x));
}

bool finite(Vec3 p) {
    return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
}

bool inside(Vec3 p, Vec3 lo, Vec3 hi, double eps = 1e-9) {
    return p.x >= lo.x - eps && p.x <= hi.x + eps &&
           p.y >= lo.y - eps && p.y <= hi.y + eps &&
           p.z >= lo.z - eps && p.z <= hi.z + eps;
}

bool solve3x3(double a_in[3][3], double b_in[3], Vec3& out) {
    double a[3][4] = {
        {a_in[0][0], a_in[0][1], a_in[0][2], b_in[0]},
        {a_in[1][0], a_in[1][1], a_in[1][2], b_in[1]},
        {a_in[2][0], a_in[2][1], a_in[2][2], b_in[2]},
    };

    for (int col = 0; col < 3; ++col) {
        int pivot = col;
        double best = std::abs(a[col][col]);
        for (int row = col + 1; row < 3; ++row) {
            const double v = std::abs(a[row][col]);
            if (v > best) {
                best = v;
                pivot = row;
            }
        }
        if (best < 1e-14) {
            return false;
        }
        if (pivot != col) {
            for (int c = col; c < 4; ++c) {
                std::swap(a[col][c], a[pivot][c]);
            }
        }
        const double div = a[col][col];
        for (int c = col; c < 4; ++c) {
            a[col][c] /= div;
        }
        for (int row = 0; row < 3; ++row) {
            if (row == col) {
                continue;
            }
            const double factor = a[row][col];
            for (int c = col; c < 4; ++c) {
                a[row][c] -= factor * a[col][c];
            }
        }
    }

    out = {a[0][3], a[1][3], a[2][3]};
    return finite(out);
}

void addTriangle(std::vector<Triangle>& triangles, Vec3 a, Vec3 b, Vec3 c) {
    const Vec3 n = cross(b - a, c - a);
    if (norm(n) > 1e-14) {
        triangles.push_back({a, b, c});
    }
}

void addQuad(std::vector<Triangle>& triangles, std::array<Vec3, 4> v, bool reverse) {
    if (reverse) {
        addTriangle(triangles, v[0], v[2], v[1]);
        addTriangle(triangles, v[0], v[3], v[2]);
    } else {
        addTriangle(triangles, v[0], v[1], v[2]);
        addTriangle(triangles, v[0], v[2], v[3]);
    }
}

struct VertexKey {
    long long x = 0;
    long long y = 0;
    long long z = 0;

    bool operator<(const VertexKey& other) const {
        if (x != other.x) return x < other.x;
        if (y != other.y) return y < other.y;
        return z < other.z;
    }
};

VertexKey keyFor(Vec3 p, double eps) {
    return {
        static_cast<long long>(std::llround(p.x / eps)),
        static_cast<long long>(std::llround(p.y / eps)),
        static_cast<long long>(std::llround(p.z / eps)),
    };
}

struct EdgeKey {
    VertexKey a{};
    VertexKey b{};

    bool operator<(const EdgeKey& other) const {
        if (a < other.a) return true;
        if (other.a < a) return false;
        return b < other.b;
    }
};

EdgeKey edgeKey(VertexKey a, VertexKey b) {
    if (b < a) {
        std::swap(a, b);
    }
    return {a, b};
}

struct FaceKey {
    std::array<VertexKey, 3> v{};

    bool operator<(const FaceKey& other) const {
        return v < other.v;
    }
};

FaceKey faceKey(VertexKey a, VertexKey b, VertexKey c) {
    std::array<VertexKey, 3> values{{a, b, c}};
    std::sort(values.begin(), values.end());
    return {values};
}

} // namespace

Vec3 operator+(Vec3 a, Vec3 b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}

Vec3 operator-(Vec3 a, Vec3 b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

Vec3 operator*(Vec3 a, double s) {
    return {a.x * s, a.y * s, a.z * s};
}

Vec3 operator/(Vec3 a, double s) {
    return {a.x / s, a.y / s, a.z / s};
}

double dot(Vec3 a, Vec3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

Vec3 cross(Vec3 a, Vec3 b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    };
}

double norm(Vec3 a) {
    return std::sqrt(dot(a, a));
}

Vec3 normalize(Vec3 a) {
    const double n = norm(a);
    if (n <= std::numeric_limits<double>::epsilon()) {
        return {1.0, 0.0, 0.0};
    }
    return a / n;
}

Vec3 clamp(Vec3 p, Vec3 lo, Vec3 hi) {
    return {
        std::max(lo.x, std::min(hi.x, p.x)),
        std::max(lo.y, std::min(hi.y, p.y)),
        std::max(lo.z, std::min(hi.z, p.z)),
    };
}

FieldKind parseFieldKind(const std::string& name) {
    if (name == "sphere") {
        return FieldKind::Sphere;
    }
    if (name == "torus") {
        return FieldKind::Torus;
    }
    if (name == "csg_box") {
        return FieldKind::CsgBox;
    }
    throw std::invalid_argument("unknown field: " + name);
}

std::string fieldName(FieldKind field) {
    switch (field) {
    case FieldKind::Sphere:
        return "sphere";
    case FieldKind::Torus:
        return "torus";
    case FieldKind::CsgBox:
        return "csg_box";
    }
    return "unknown";
}

Vec3 samplePosition(GridSize grid, int i, int j, int k) {
    return {
        -1.0 + 2.0 * static_cast<double>(i) / static_cast<double>(grid.nx),
        -1.0 + 2.0 * static_cast<double>(j) / static_cast<double>(grid.ny),
        -1.0 + 2.0 * static_cast<double>(k) / static_cast<double>(grid.nz),
    };
}

double fieldValue(FieldKind field, Vec3 p) {
    switch (field) {
    case FieldKind::Sphere:
        return std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z) - 0.62;
    case FieldKind::Torus: {
        const double major = 0.55;
        const double minor = 0.18;
        const double q = std::sqrt(p.x * p.x + p.y * p.y) - major;
        return q * q + p.z * p.z - minor * minor;
    }
    case FieldKind::CsgBox: {
        const double bx = std::abs(p.x) - 0.45;
        const double by = std::abs(p.y) - 0.35;
        const double bz = std::abs(p.z) - 0.25;
        return std::max({bx, by, bz});
    }
    }
    return 1.0;
}

Vec3 fieldNormal(FieldKind field, Vec3 p, double h) {
    const Vec3 dx{h, 0.0, 0.0};
    const Vec3 dy{0.0, h, 0.0};
    const Vec3 dz{0.0, 0.0, h};
    const double gx = fieldValue(field, p + dx) - fieldValue(field, p - dx);
    const double gy = fieldValue(field, p + dy) - fieldValue(field, p - dy);
    const double gz = fieldValue(field, p + dz) - fieldValue(field, p - dz);
    return normalize({gx, gy, gz});
}

Range splitRange(int total, int parts, int coord) {
    if (parts <= 0 || coord < 0 || coord >= parts) {
        throw std::invalid_argument("invalid splitRange arguments");
    }
    const int begin = static_cast<int>((static_cast<long long>(total) * coord) / parts);
    const int end = static_cast<int>((static_cast<long long>(total) * (coord + 1)) / parts);
    return {begin, end};
}

int ownerCoordForIndex(int total, int parts, int index) {
    if (index < 0 || index >= total) {
        throw std::out_of_range("index outside decomposition");
    }
    for (int c = 0; c < parts; ++c) {
        const Range r = splitRange(total, parts, c);
        if (index >= r.begin && index < r.end) {
            return c;
        }
    }
    return parts - 1;
}

std::uint64_t cellGlobalId(GridSize grid, int i, int j, int k) {
    return static_cast<std::uint64_t>(i) +
           static_cast<std::uint64_t>(grid.nx) *
               (static_cast<std::uint64_t>(j) +
                static_cast<std::uint64_t>(grid.ny) * static_cast<std::uint64_t>(k));
}

bool empty(Box b) {
    return b.x0 >= b.x1 || b.y0 >= b.y1 || b.z0 >= b.z1;
}

Box intersect(Box a, Box b) {
    return {
        std::max(a.x0, b.x0), std::min(a.x1, b.x1),
        std::max(a.y0, b.y0), std::min(a.y1, b.y1),
        std::max(a.z0, b.z0), std::min(a.z1, b.z1),
    };
}

std::int64_t volume(Box b) {
    if (empty(b)) {
        return 0;
    }
    return static_cast<std::int64_t>(b.x1 - b.x0) *
           static_cast<std::int64_t>(b.y1 - b.y0) *
           static_cast<std::int64_t>(b.z1 - b.z0);
}

CellVertex computeCellVertex(
    GridSize grid,
    FieldKind field,
    int i,
    int j,
    int k,
    const std::function<double(int, int, int)>& sample) {
    std::array<double, 8> values{};
    std::array<Vec3, 8> positions{};
    for (std::size_t c = 0; c < kCornerOffsets.size(); ++c) {
        const auto& o = kCornerOffsets[c];
        values[c] = sample(i + o[0], j + o[1], k + o[2]);
        positions[c] = samplePosition(grid, i + o[0], j + o[1], k + o[2]);
    }

    std::vector<Vec3> crossings;
    std::vector<Vec3> normals;
    crossings.reserve(12);
    normals.reserve(12);

    const double h = 0.5 * std::min({2.0 / grid.nx, 2.0 / grid.ny, 2.0 / grid.nz});
    for (const auto& edge : kCellEdges) {
        const int a = edge[0];
        const int b = edge[1];
        if (!signChanged(values[a], values[b])) {
            continue;
        }
        const double denom = values[a] - values[b];
        const double t = std::abs(denom) <= 1e-15 ? 0.5 : clamp01(values[a] / denom);
        const Vec3 p = positions[a] * (1.0 - t) + positions[b] * t;
        crossings.push_back(p);
        normals.push_back(fieldNormal(field, p, h));
    }

    CellVertex vertex;
    vertex.id = cellGlobalId(grid, i, j, k);
    if (crossings.empty()) {
        return vertex;
    }

    double a[3][3] = {
        {kQefRegularization, 0.0, 0.0},
        {0.0, kQefRegularization, 0.0},
        {0.0, 0.0, kQefRegularization},
    };
    double b[3] = {0.0, 0.0, 0.0};
    for (std::size_t n = 0; n < normals.size(); ++n) {
        const Vec3 normal = normals[n];
        const Vec3 point = crossings[n];
        const double rhs = dot(normal, point);
        const double nv[3] = {normal.x, normal.y, normal.z};
        for (int r = 0; r < 3; ++r) {
            b[r] += nv[r] * rhs;
            for (int c = 0; c < 3; ++c) {
                a[r][c] += nv[r] * nv[c];
            }
        }
    }

    Vec3 qef{};
    const Vec3 lo = positions[0];
    const Vec3 hi = positions[7];
    const bool solved = solve3x3(a, b, qef);

    Vec3 average{};
    for (Vec3 p : crossings) {
        average = average + p;
    }
    average = average / static_cast<double>(crossings.size());

    vertex.active = true;
    if (solved && inside(qef, lo, hi)) {
        vertex.position = qef;
        vertex.fallback = false;
    } else {
        vertex.position = clamp(average, lo, hi);
        vertex.fallback = true;
    }
    return vertex;
}

Mesh generateSerialMesh(GridSize grid, FieldKind field) {
    Mesh mesh;
    std::vector<CellVertex> cells(static_cast<std::size_t>(grid.nx) * grid.ny * grid.nz);

    auto sample = [&](int i, int j, int k) {
        return fieldValue(field, samplePosition(grid, i, j, k));
    };
    auto cellAt = [&](int i, int j, int k) -> CellVertex& {
        return cells[static_cast<std::size_t>(cellGlobalId(grid, i, j, k))];
    };

    for (int k = 0; k < grid.nz; ++k) {
        for (int j = 0; j < grid.ny; ++j) {
            for (int i = 0; i < grid.nx; ++i) {
                CellVertex vertex = computeCellVertex(grid, field, i, j, k, sample);
                if (vertex.active) {
                    ++mesh.active_cells;
                    if (vertex.fallback) {
                        ++mesh.fallback_cells;
                    }
                }
                cellAt(i, j, k) = vertex;
            }
        }
    }

    auto activePos = [&](int i, int j, int k, Vec3& out) {
        if (i < 0 || i >= grid.nx || j < 0 || j >= grid.ny || k < 0 || k >= grid.nz) {
            return false;
        }
        const CellVertex& v = cellAt(i, j, k);
        if (!v.active) {
            return false;
        }
        out = v.position;
        return true;
    };

    for (int k = 1; k < grid.nz; ++k) {
        for (int j = 1; j < grid.ny; ++j) {
            for (int i = 0; i < grid.nx; ++i) {
                if (!signChanged(sample(i, j, k), sample(i + 1, j, k))) {
                    continue;
                }
                std::array<Vec3, 4> v{};
                if (activePos(i, j - 1, k - 1, v[0]) &&
                    activePos(i, j, k - 1, v[1]) &&
                    activePos(i, j, k, v[2]) &&
                    activePos(i, j - 1, k, v[3])) {
                    addQuad(mesh.triangles, v, sample(i, j, k) < sample(i + 1, j, k));
                }
            }
        }
    }

    for (int k = 1; k < grid.nz; ++k) {
        for (int j = 0; j < grid.ny; ++j) {
            for (int i = 1; i < grid.nx; ++i) {
                if (!signChanged(sample(i, j, k), sample(i, j + 1, k))) {
                    continue;
                }
                std::array<Vec3, 4> v{};
                if (activePos(i - 1, j, k - 1, v[0]) &&
                    activePos(i, j, k - 1, v[1]) &&
                    activePos(i, j, k, v[2]) &&
                    activePos(i - 1, j, k, v[3])) {
                    addQuad(mesh.triangles, v, sample(i, j, k) >= sample(i, j + 1, k));
                }
            }
        }
    }

    for (int k = 0; k < grid.nz; ++k) {
        for (int j = 1; j < grid.ny; ++j) {
            for (int i = 1; i < grid.nx; ++i) {
                if (!signChanged(sample(i, j, k), sample(i, j, k + 1))) {
                    continue;
                }
                std::array<Vec3, 4> v{};
                if (activePos(i - 1, j - 1, k, v[0]) &&
                    activePos(i, j - 1, k, v[1]) &&
                    activePos(i, j, k, v[2]) &&
                    activePos(i - 1, j, k, v[3])) {
                    addQuad(mesh.triangles, v, sample(i, j, k) < sample(i, j, k + 1));
                }
            }
        }
    }

    return mesh;
}

MeshValidation validateMesh(const std::vector<Triangle>& triangles, double eps) {
    MeshValidation result;
    std::map<EdgeKey, int> edge_counts;
    std::set<FaceKey> faces;

    for (const Triangle& tri : triangles) {
        if (!finite(tri.a) || !finite(tri.b) || !finite(tri.c)) {
            ++result.non_finite_vertices;
            result.ok = false;
            continue;
        }

        const double area2 = norm(cross(tri.b - tri.a, tri.c - tri.a));
        if (area2 <= eps) {
            ++result.zero_area_faces;
            result.ok = false;
        }

        const VertexKey a = keyFor(tri.a, eps);
        const VertexKey b = keyFor(tri.b, eps);
        const VertexKey c = keyFor(tri.c, eps);
        const FaceKey fk = faceKey(a, b, c);
        if (!faces.insert(fk).second) {
            ++result.duplicate_faces;
            result.ok = false;
        }

        ++edge_counts[edgeKey(a, b)];
        ++edge_counts[edgeKey(b, c)];
        ++edge_counts[edgeKey(c, a)];
    }

    for (const auto& entry : edge_counts) {
        if (entry.second != 2) {
            ++result.non_manifold_edges;
        }
    }
    if (result.non_manifold_edges != 0) {
        result.ok = false;
    }

    std::ostringstream out;
    out << "triangles=" << triangles.size()
        << " duplicate_faces=" << result.duplicate_faces
        << " non_manifold_edges=" << result.non_manifold_edges
        << " zero_area_faces=" << result.zero_area_faces
        << " non_finite_vertices=" << result.non_finite_vertices
        << " ok=" << (result.ok ? "true" : "false");
    result.summary = out.str();
    return result;
}

} // namespace dc
