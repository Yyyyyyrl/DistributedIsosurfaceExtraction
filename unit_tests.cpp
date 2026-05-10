#include "dc_core.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void testFields() {
    require(dc::fieldValue(dc::FieldKind::Sphere, {0.0, 0.0, 0.0}) < 0.0, "sphere center should be inside");
    require(dc::fieldValue(dc::FieldKind::Sphere, {1.0, 1.0, 1.0}) > 0.0, "sphere corner should be outside");
    require(dc::fieldValue(dc::FieldKind::Torus, {0.55, 0.0, 0.0}) < 0.0, "torus tube center should be inside");
    require(dc::fieldValue(dc::FieldKind::CsgBox, {0.0, 0.0, 0.0}) < 0.0, "box center should be inside");
    require(dc::parseFieldKind("sphere") == dc::FieldKind::Sphere, "sphere parser failed");
    bool threw = false;
    try {
        (void)dc::parseFieldKind("missing");
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "unknown field should throw");
}

void testGridAndOwnershipHelpers() {
    const dc::GridSize grid{8, 10, 12};
    const dc::Vec3 lo = dc::samplePosition(grid, 0, 0, 0);
    const dc::Vec3 hi = dc::samplePosition(grid, 8, 10, 12);
    require(std::abs(lo.x + 1.0) < 1e-12, "grid low x mismatch");
    require(std::abs(hi.z - 1.0) < 1e-12, "grid high z mismatch");
    require(dc::cellGlobalId(grid, 1, 2, 3) == 1 + 8ull * (2 + 10ull * 3), "global cell ID mismatch");

    const dc::Range r0 = dc::splitRange(10, 3, 0);
    const dc::Range r1 = dc::splitRange(10, 3, 1);
    const dc::Range r2 = dc::splitRange(10, 3, 2);
    require(r0.begin == 0 && r0.end == r1.begin, "split range lower boundary mismatch");
    require(r1.end == r2.begin && r2.end == 10, "split range upper boundary mismatch");
    require(dc::ownerCoordForIndex(10, 3, 0) == 0, "owner coord start mismatch");
    require(dc::ownerCoordForIndex(10, 3, 9) == 2, "owner coord end mismatch");
}

void testCellVertexAndSerialMesh() {
    const dc::GridSize grid{24, 24, 24};
    auto sample = [&](int i, int j, int k) {
        return dc::fieldValue(dc::FieldKind::Sphere, dc::samplePosition(grid, i, j, k));
    };

    bool saw_active = false;
    for (int k = 0; k < grid.nz && !saw_active; ++k) {
        for (int j = 0; j < grid.ny && !saw_active; ++j) {
            for (int i = 0; i < grid.nx && !saw_active; ++i) {
                const dc::CellVertex v = dc::computeCellVertex(grid, dc::FieldKind::Sphere, i, j, k, sample);
                if (v.active) {
                    saw_active = true;
                    const dc::Vec3 lo = dc::samplePosition(grid, i, j, k);
                    const dc::Vec3 hi = dc::samplePosition(grid, i + 1, j + 1, k + 1);
                    require(v.position.x >= lo.x - 1e-9 && v.position.x <= hi.x + 1e-9, "cell vertex x outside cell");
                    require(v.position.y >= lo.y - 1e-9 && v.position.y <= hi.y + 1e-9, "cell vertex y outside cell");
                    require(v.position.z >= lo.z - 1e-9 && v.position.z <= hi.z + 1e-9, "cell vertex z outside cell");
                }
            }
        }
    }
    require(saw_active, "expected at least one active cell");

    for (const dc::FieldKind field : {dc::FieldKind::Sphere, dc::FieldKind::Torus, dc::FieldKind::CsgBox}) {
        const dc::Mesh mesh = dc::generateSerialMesh({18, 18, 18}, field);
        require(mesh.active_cells > 0, "expected active cells in serial mesh");
        require(!mesh.triangles.empty(), "expected serial triangles");
        const dc::MeshValidation validation = dc::validateMesh(mesh.triangles, 1e-7);
        require(validation.ok, validation.summary.c_str());
    }
}

void testBoxOperations() {
    const dc::Box a{0, 3, 0, 3, 0, 3};
    const dc::Box b{2, 5, 1, 2, -1, 1};
    const dc::Box c = dc::intersect(a, b);
    require(c.x0 == 2 && c.x1 == 3, "box intersection x mismatch");
    require(c.y0 == 1 && c.y1 == 2, "box intersection y mismatch");
    require(c.z0 == 0 && c.z1 == 1, "box intersection z mismatch");
    require(dc::volume(c) == 1, "box volume mismatch");
    require(dc::empty(dc::intersect(a, {5, 6, 0, 1, 0, 1})), "expected empty box intersection");
}

} // namespace

int main() {
    testFields();
    testGridAndOwnershipHelpers();
    testCellVertexAndSerialMesh();
    testBoxOperations();
    std::cout << "dc_unit_tests passed\n";
    return 0;
}
