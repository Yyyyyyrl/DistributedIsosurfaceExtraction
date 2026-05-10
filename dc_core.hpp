#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace dc {

struct Vec3 {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

Vec3 operator+(Vec3 a, Vec3 b);
Vec3 operator-(Vec3 a, Vec3 b);
Vec3 operator*(Vec3 a, double s);
Vec3 operator/(Vec3 a, double s);
double dot(Vec3 a, Vec3 b);
Vec3 cross(Vec3 a, Vec3 b);
double norm(Vec3 a);
Vec3 normalize(Vec3 a);
Vec3 clamp(Vec3 p, Vec3 lo, Vec3 hi);

struct GridSize {
    int nx = 0;
    int ny = 0;
    int nz = 0;
};

struct Range {
    int begin = 0;
    int end = 0;
};

struct Box {
    int x0 = 0;
    int x1 = 0;
    int y0 = 0;
    int y1 = 0;
    int z0 = 0;
    int z1 = 0;
};

enum class FieldKind {
    Sphere,
    Torus,
    CsgBox
};

struct CellVertex {
    bool active = false;
    bool fallback = false;
    std::uint64_t id = 0;
    Vec3 position{};
};

struct Triangle {
    Vec3 a{};
    Vec3 b{};
    Vec3 c{};
};

struct Mesh {
    std::vector<Triangle> triangles;
    std::size_t active_cells = 0;
    std::size_t fallback_cells = 0;
};

struct MeshValidation {
    bool ok = true;
    std::size_t duplicate_faces = 0;
    std::size_t non_manifold_edges = 0;
    std::size_t zero_area_faces = 0;
    std::size_t non_finite_vertices = 0;
    std::string summary;
};

FieldKind parseFieldKind(const std::string& name);
std::string fieldName(FieldKind field);

Vec3 samplePosition(GridSize grid, int i, int j, int k);
double fieldValue(FieldKind field, Vec3 p);
Vec3 fieldNormal(FieldKind field, Vec3 p, double h);

Range splitRange(int total, int parts, int coord);
int ownerCoordForIndex(int total, int parts, int index);
std::uint64_t cellGlobalId(GridSize grid, int i, int j, int k);

bool empty(Box b);
Box intersect(Box a, Box b);
std::int64_t volume(Box b);

CellVertex computeCellVertex(
    GridSize grid,
    FieldKind field,
    int i,
    int j,
    int k,
    const std::function<double(int, int, int)>& sample);

Mesh generateSerialMesh(GridSize grid, FieldKind field);
MeshValidation validateMesh(const std::vector<Triangle>& triangles, double eps = 1e-8);

} // namespace dc
