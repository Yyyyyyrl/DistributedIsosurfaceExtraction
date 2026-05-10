#include "dc_core.hpp"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Options {
    dc::GridSize grid{64, 64, 64};
    dc::FieldKind field = dc::FieldKind::Sphere;
    std::string comm = "isend";
    std::array<int, 3> dims{0, 0, 0};
    std::string output;
    std::string metrics;
    bool validate = false;
};

struct Timings {
    double scalar_sampling = 0.0;
    double scalar_halo = 0.0;
    double qef_interior = 0.0;
    double qef_boundary = 0.0;
    double vertex_exchange = 0.0;
    double face_generation = 0.0;
    double total = 0.0;
};

struct Counters {
    long long bytes_moved = 0;
    long long comm_ops = 0;
    long long active_cells = 0;
    long long fallback_cells = 0;
    long long triangles = 0;
};

struct RankBoxes {
    dc::Box owned_cells;
    dc::Box ext_cells;
    dc::Box owned_samples;
    dc::Box ext_samples;
};

struct Decomp {
    MPI_Comm cart = MPI_COMM_NULL;
    int rank = 0;
    int size = 1;
    std::array<int, 3> dims{1, 1, 1};
    std::array<int, 3> coords{0, 0, 0};
    RankBoxes boxes;
};

struct PackedVertex {
    std::uint64_t id = 0;
    int active = 0;
    int fallback = 0;
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

struct PackedTriangle {
    double p[9] = {};
};

template <typename T>
class Array3 {
public:
    Array3() = default;

    explicit Array3(dc::Box box, T value = T{}) : box_(box) {
        data_.assign(static_cast<std::size_t>(dc::volume(box)), value);
    }

    T& at(int x, int y, int z) {
        return data_[index(x, y, z)];
    }

    const T& at(int x, int y, int z) const {
        return data_[index(x, y, z)];
    }

    dc::Box box() const {
        return box_;
    }

private:
    std::size_t index(int x, int y, int z) const {
        const std::size_t nx = static_cast<std::size_t>(box_.x1 - box_.x0);
        const std::size_t ny = static_cast<std::size_t>(box_.y1 - box_.y0);
        return static_cast<std::size_t>(z - box_.z0) * ny * nx +
               static_cast<std::size_t>(y - box_.y0) * nx +
               static_cast<std::size_t>(x - box_.x0);
    }

    dc::Box box_{};
    std::vector<T> data_;
};

struct TimeStats {
    double min = 0.0;
    double mean = 0.0;
    double max = 0.0;
};

bool signChanged(double a, double b) {
    return (a < 0.0 && b >= 0.0) || (a >= 0.0 && b < 0.0);
}

int toInt(std::int64_t value, const char* what) {
    if (value > static_cast<std::int64_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error(std::string(what) + " exceeds MPI int count range");
    }
    return static_cast<int>(value);
}

void usage(int rank) {
    if (rank != 0) {
        return;
    }
    std::cerr
        << "Usage: dc_mpi --nx N --ny N --nz N --field sphere|torus|csg_box "
        << "--comm isend|rma --px X --py Y --pz Z [--output mesh.obj] "
        << "[--metrics metrics.csv] [--validate]\n";
}

Options parseArgs(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto needValue = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                throw std::invalid_argument(std::string("missing value for ") + name);
            }
            return argv[++i];
        };

        if (arg == "--nx") {
            options.grid.nx = std::stoi(needValue("--nx"));
        } else if (arg == "--ny") {
            options.grid.ny = std::stoi(needValue("--ny"));
        } else if (arg == "--nz") {
            options.grid.nz = std::stoi(needValue("--nz"));
        } else if (arg == "--field") {
            options.field = dc::parseFieldKind(needValue("--field"));
        } else if (arg == "--comm") {
            options.comm = needValue("--comm");
        } else if (arg == "--px") {
            options.dims[0] = std::stoi(needValue("--px"));
        } else if (arg == "--py") {
            options.dims[1] = std::stoi(needValue("--py"));
        } else if (arg == "--pz") {
            options.dims[2] = std::stoi(needValue("--pz"));
        } else if (arg == "--output") {
            options.output = needValue("--output");
        } else if (arg == "--metrics") {
            options.metrics = needValue("--metrics");
        } else if (arg == "--validate") {
            options.validate = true;
        } else if (arg == "--help" || arg == "-h") {
            options.grid.nx = -1;
            return options;
        } else {
            throw std::invalid_argument("unknown argument: " + arg);
        }
    }

    if (options.grid.nx <= 1 || options.grid.ny <= 1 || options.grid.nz <= 1) {
        throw std::invalid_argument("grid dimensions must be greater than 1");
    }
    if (options.comm != "isend" && options.comm != "rma") {
        throw std::invalid_argument("--comm must be isend or rma");
    }
    return options;
}

RankBoxes boxesForCoords(dc::GridSize grid, std::array<int, 3> dims, std::array<int, 3> coords) {
    const dc::Range rx = dc::splitRange(grid.nx, dims[0], coords[0]);
    const dc::Range ry = dc::splitRange(grid.ny, dims[1], coords[1]);
    const dc::Range rz = dc::splitRange(grid.nz, dims[2], coords[2]);

    RankBoxes boxes;
    boxes.owned_cells = {rx.begin, rx.end, ry.begin, ry.end, rz.begin, rz.end};
    boxes.ext_cells = {
        std::max(0, rx.begin - 1), std::min(grid.nx, rx.end + 1),
        std::max(0, ry.begin - 1), std::min(grid.ny, ry.end + 1),
        std::max(0, rz.begin - 1), std::min(grid.nz, rz.end + 1),
    };
    boxes.owned_samples = {rx.begin, rx.end + 1, ry.begin, ry.end + 1, rz.begin, rz.end + 1};
    boxes.ext_samples = {
        std::max(0, rx.begin - 1), std::min(grid.nx, rx.end + 1) + 1,
        std::max(0, ry.begin - 1), std::min(grid.ny, ry.end + 1) + 1,
        std::max(0, rz.begin - 1), std::min(grid.nz, rz.end + 1) + 1,
    };
    return boxes;
}

std::vector<std::array<int, 3>> neighborDirections() {
    std::vector<std::array<int, 3>> dirs;
    dirs.reserve(26);
    for (int dz = -1; dz <= 1; ++dz) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx != 0 || dy != 0 || dz != 0) {
                    dirs.push_back({dx, dy, dz});
                }
            }
        }
    }
    return dirs;
}

int dirIndex(std::array<int, 3> d) {
    return (d[0] + 1) + 3 * (d[1] + 1) + 9 * (d[2] + 1);
}

std::array<int, 3> negate(std::array<int, 3> d) {
    return {-d[0], -d[1], -d[2]};
}

bool neighborCoords(const Decomp& decomp, std::array<int, 3> d, std::array<int, 3>& out) {
    for (int axis = 0; axis < 3; ++axis) {
        out[axis] = decomp.coords[axis] + d[axis];
        if (out[axis] < 0 || out[axis] >= decomp.dims[axis]) {
            return false;
        }
    }
    return true;
}

int cartRank(MPI_Comm cart, std::array<int, 3> coords) {
    int rank = MPI_PROC_NULL;
    int c[3] = {coords[0], coords[1], coords[2]};
    MPI_Cart_rank(cart, c, &rank);
    return rank;
}

int ownerRankForCell(const Decomp& decomp, dc::GridSize grid, int i, int j, int k) {
    const std::array<int, 3> owner{
        dc::ownerCoordForIndex(grid.nx, decomp.dims[0], i),
        dc::ownerCoordForIndex(grid.ny, decomp.dims[1], j),
        dc::ownerCoordForIndex(grid.nz, decomp.dims[2], k),
    };
    return cartRank(decomp.cart, owner);
}

template <typename T>
std::vector<T> packBox(const Array3<T>& source, dc::Box box) {
    std::vector<T> packed;
    packed.reserve(static_cast<std::size_t>(dc::volume(box)));
    for (int z = box.z0; z < box.z1; ++z) {
        for (int y = box.y0; y < box.y1; ++y) {
            for (int x = box.x0; x < box.x1; ++x) {
                packed.push_back(source.at(x, y, z));
            }
        }
    }
    return packed;
}

template <typename T>
void unpackBox(Array3<T>& target, dc::Box box, const std::vector<T>& packed) {
    std::size_t index = 0;
    for (int z = box.z0; z < box.z1; ++z) {
        for (int y = box.y0; y < box.y1; ++y) {
            for (int x = box.x0; x < box.x1; ++x) {
                target.at(x, y, z) = packed[index++];
            }
        }
    }
}

template <typename T>
std::size_t flatIndex(dc::Box box, int x, int y, int z) {
    const std::size_t nx = static_cast<std::size_t>(box.x1 - box.x0);
    const std::size_t ny = static_cast<std::size_t>(box.y1 - box.y0);
    return static_cast<std::size_t>(z - box.z0) * ny * nx +
           static_cast<std::size_t>(y - box.y0) * nx +
           static_cast<std::size_t>(x - box.x0);
}

template <typename T>
struct IsendEntry {
    int rank = MPI_PROC_NULL;
    int send_tag = 0;
    int recv_tag = 0;
    dc::Box send_box{};
    dc::Box recv_box{};
    std::vector<T> send;
    std::vector<T> recv;
};

template <typename T>
struct IsendExchange {
    std::vector<IsendEntry<T>> entries;
    std::vector<MPI_Request> requests;
    long long bytes = 0;
    long long ops = 0;
};

template <typename T>
IsendExchange<T> beginIsendExchange(
    const Decomp& decomp,
    dc::GridSize grid,
    const Array3<T>& source,
    dc::Box owned_box,
    dc::Box ext_box,
    bool samples) {
    IsendExchange<T> exchange;
    for (const auto d : neighborDirections()) {
        std::array<int, 3> nc{};
        if (!neighborCoords(decomp, d, nc)) {
            continue;
        }
        const RankBoxes nb = boxesForCoords(grid, decomp.dims, nc);
        const dc::Box n_owned = samples ? nb.owned_samples : nb.owned_cells;
        const dc::Box n_ext = samples ? nb.ext_samples : nb.ext_cells;
        const dc::Box send_box = dc::intersect(owned_box, n_ext);
        const dc::Box recv_box = dc::intersect(ext_box, n_owned);
        if (dc::empty(send_box) && dc::empty(recv_box)) {
            continue;
        }
        IsendEntry<T> entry;
        entry.rank = cartRank(decomp.cart, nc);
        entry.send_tag = 100 + dirIndex(d);
        entry.recv_tag = 100 + dirIndex(negate(d));
        entry.send_box = send_box;
        entry.recv_box = recv_box;
        if (!dc::empty(send_box)) {
            entry.send = packBox(source, send_box);
        }
        if (!dc::empty(recv_box)) {
            entry.recv.resize(static_cast<std::size_t>(dc::volume(recv_box)));
        }
        exchange.entries.push_back(std::move(entry));
    }

    for (auto& entry : exchange.entries) {
        if (!entry.recv.empty()) {
            MPI_Request request = MPI_REQUEST_NULL;
            MPI_Irecv(entry.recv.data(),
                      toInt(static_cast<std::int64_t>(entry.recv.size() * sizeof(T)), "receive buffer"),
                      MPI_BYTE,
                      entry.rank,
                      entry.recv_tag,
                      decomp.cart,
                      &request);
            exchange.requests.push_back(request);
            exchange.bytes += static_cast<long long>(entry.recv.size() * sizeof(T));
            ++exchange.ops;
        }
    }
    for (auto& entry : exchange.entries) {
        if (!entry.send.empty()) {
            MPI_Request request = MPI_REQUEST_NULL;
            MPI_Isend(entry.send.data(),
                      toInt(static_cast<std::int64_t>(entry.send.size() * sizeof(T)), "send buffer"),
                      MPI_BYTE,
                      entry.rank,
                      entry.send_tag,
                      decomp.cart,
                      &request);
            exchange.requests.push_back(request);
            exchange.bytes += static_cast<long long>(entry.send.size() * sizeof(T));
            ++exchange.ops;
        }
    }
    return exchange;
}

template <typename T>
void finishIsendExchange(IsendExchange<T>& exchange, Array3<T>& target) {
    if (!exchange.requests.empty()) {
        MPI_Waitall(static_cast<int>(exchange.requests.size()), exchange.requests.data(), MPI_STATUSES_IGNORE);
    }
    for (const auto& entry : exchange.entries) {
        if (!entry.recv.empty()) {
            unpackBox(target, entry.recv_box, entry.recv);
        }
    }
}

template <typename T>
std::vector<T> packOwnedFlat(const Array3<T>& source, dc::Box owned_box) {
    return packBox(source, owned_box);
}

template <typename T>
Counters rmaGetExchange(
    const Decomp& decomp,
    dc::GridSize grid,
    MPI_Win win,
    Array3<T>& target,
    dc::Box ext_box,
    bool samples) {
    Counters counters;
    for (const auto d : neighborDirections()) {
        std::array<int, 3> nc{};
        if (!neighborCoords(decomp, d, nc)) {
            continue;
        }
        const RankBoxes nb = boxesForCoords(grid, decomp.dims, nc);
        const dc::Box n_owned = samples ? nb.owned_samples : nb.owned_cells;
        const dc::Box recv_box = dc::intersect(ext_box, n_owned);
        if (dc::empty(recv_box)) {
            continue;
        }
        const int nrank = cartRank(decomp.cart, nc);
        const int row_len = recv_box.x1 - recv_box.x0;
        for (int z = recv_box.z0; z < recv_box.z1; ++z) {
            for (int y = recv_box.y0; y < recv_box.y1; ++y) {
                const std::size_t src_index = flatIndex<T>(n_owned, recv_box.x0, y, z);
                const MPI_Aint target_disp = static_cast<MPI_Aint>(src_index * sizeof(T));
                const int byte_count = toInt(static_cast<std::int64_t>(row_len * sizeof(T)), "RMA row");
                MPI_Get(&target.at(recv_box.x0, y, z),
                        byte_count,
                        MPI_BYTE,
                        nrank,
                        target_disp,
                        byte_count,
                        MPI_BYTE,
                        win);
                counters.bytes_moved += byte_count;
                ++counters.comm_ops;
            }
        }
    }
    return counters;
}

PackedVertex packCellVertex(const dc::CellVertex& vertex) {
    return {
        vertex.id,
        vertex.active ? 1 : 0,
        vertex.fallback ? 1 : 0,
        vertex.position.x,
        vertex.position.y,
        vertex.position.z,
    };
}

bool isBoundaryCell(dc::Box owned, int i, int j, int k) {
    return i == owned.x0 || i == owned.x1 - 1 ||
           j == owned.y0 || j == owned.y1 - 1 ||
           k == owned.z0 || k == owned.z1 - 1;
}

Counters computeOwnedCells(
    Array3<PackedVertex>& vertices,
    const Array3<double>& samples,
    dc::GridSize grid,
    dc::FieldKind field,
    dc::Box owned,
    bool boundary) {
    Counters counters;
    auto sample = [&](int i, int j, int k) {
        return samples.at(i, j, k);
    };
    for (int z = owned.z0; z < owned.z1; ++z) {
        for (int y = owned.y0; y < owned.y1; ++y) {
            for (int x = owned.x0; x < owned.x1; ++x) {
                if (isBoundaryCell(owned, x, y, z) != boundary) {
                    continue;
                }
                const dc::CellVertex vertex = dc::computeCellVertex(grid, field, x, y, z, sample);
                vertices.at(x, y, z) = packCellVertex(vertex);
                if (vertex.active) {
                    ++counters.active_cells;
                    if (vertex.fallback) {
                        ++counters.fallback_cells;
                    }
                }
            }
        }
    }
    return counters;
}

bool vertexPosition(const Array3<PackedVertex>& vertices, int x, int y, int z, dc::Vec3& out) {
    const PackedVertex& v = vertices.at(x, y, z);
    if (!v.active) {
        return false;
    }
    out = {v.x, v.y, v.z};
    return true;
}

void addTriangle(std::vector<dc::Triangle>& triangles, dc::Vec3 a, dc::Vec3 b, dc::Vec3 c) {
    if (dc::norm(dc::cross(b - a, c - a)) > 1e-14) {
        triangles.push_back({a, b, c});
    }
}

void addQuad(std::vector<dc::Triangle>& triangles, std::array<dc::Vec3, 4> v, bool reverse) {
    if (reverse) {
        addTriangle(triangles, v[0], v[2], v[1]);
        addTriangle(triangles, v[0], v[3], v[2]);
    } else {
        addTriangle(triangles, v[0], v[1], v[2]);
        addTriangle(triangles, v[0], v[2], v[3]);
    }
}

bool ownedByThisRank(
    const Decomp& decomp,
    dc::GridSize grid,
    const std::vector<std::array<int, 3>>& cells) {
    std::uint64_t min_id = std::numeric_limits<std::uint64_t>::max();
    std::array<int, 3> min_cell{0, 0, 0};
    for (const auto c : cells) {
        const std::uint64_t id = dc::cellGlobalId(grid, c[0], c[1], c[2]);
        if (id < min_id) {
            min_id = id;
            min_cell = c;
        }
    }
    return ownerRankForCell(decomp, grid, min_cell[0], min_cell[1], min_cell[2]) == decomp.rank;
}

std::vector<dc::Triangle> generateDistributedFaces(
    const Decomp& decomp,
    dc::GridSize grid,
    const Array3<double>& samples,
    const Array3<PackedVertex>& vertices) {
    std::vector<dc::Triangle> triangles;
    const dc::Box ext = decomp.boxes.ext_cells;

    for (int z = std::max(1, ext.z0 + 1); z < std::min(grid.nz, ext.z1); ++z) {
        for (int y = std::max(1, ext.y0 + 1); y < std::min(grid.ny, ext.y1); ++y) {
            for (int x = std::max(0, ext.x0); x < std::min(grid.nx, ext.x1); ++x) {
                if (!signChanged(samples.at(x, y, z), samples.at(x + 1, y, z))) {
                    continue;
                }
                std::array<dc::Vec3, 4> v{};
                if (vertexPosition(vertices, x, y - 1, z - 1, v[0]) &&
                    vertexPosition(vertices, x, y, z - 1, v[1]) &&
                    vertexPosition(vertices, x, y, z, v[2]) &&
                    vertexPosition(vertices, x, y - 1, z, v[3])) {
                    const std::vector<std::array<int, 3>> cells{
                        {x, y - 1, z - 1}, {x, y, z - 1}, {x, y, z}, {x, y - 1, z}};
                    if (ownedByThisRank(decomp, grid, cells)) {
                        addQuad(triangles, v, samples.at(x, y, z) < samples.at(x + 1, y, z));
                    }
                }
            }
        }
    }

    for (int z = std::max(1, ext.z0 + 1); z < std::min(grid.nz, ext.z1); ++z) {
        for (int y = std::max(0, ext.y0); y < std::min(grid.ny, ext.y1); ++y) {
            for (int x = std::max(1, ext.x0 + 1); x < std::min(grid.nx, ext.x1); ++x) {
                if (!signChanged(samples.at(x, y, z), samples.at(x, y + 1, z))) {
                    continue;
                }
                std::array<dc::Vec3, 4> v{};
                if (vertexPosition(vertices, x - 1, y, z - 1, v[0]) &&
                    vertexPosition(vertices, x, y, z - 1, v[1]) &&
                    vertexPosition(vertices, x, y, z, v[2]) &&
                    vertexPosition(vertices, x - 1, y, z, v[3])) {
                    const std::vector<std::array<int, 3>> cells{
                        {x - 1, y, z - 1}, {x, y, z - 1}, {x, y, z}, {x - 1, y, z}};
                    if (ownedByThisRank(decomp, grid, cells)) {
                        addQuad(triangles, v, samples.at(x, y, z) >= samples.at(x, y + 1, z));
                    }
                }
            }
        }
    }

    for (int z = std::max(0, ext.z0); z < std::min(grid.nz, ext.z1); ++z) {
        for (int y = std::max(1, ext.y0 + 1); y < std::min(grid.ny, ext.y1); ++y) {
            for (int x = std::max(1, ext.x0 + 1); x < std::min(grid.nx, ext.x1); ++x) {
                if (!signChanged(samples.at(x, y, z), samples.at(x, y, z + 1))) {
                    continue;
                }
                std::array<dc::Vec3, 4> v{};
                if (vertexPosition(vertices, x - 1, y - 1, z, v[0]) &&
                    vertexPosition(vertices, x, y - 1, z, v[1]) &&
                    vertexPosition(vertices, x, y, z, v[2]) &&
                    vertexPosition(vertices, x - 1, y, z, v[3])) {
                    const std::vector<std::array<int, 3>> cells{
                        {x - 1, y - 1, z}, {x, y - 1, z}, {x, y, z}, {x - 1, y, z}};
                    if (ownedByThisRank(decomp, grid, cells)) {
                        addQuad(triangles, v, samples.at(x, y, z) < samples.at(x, y, z + 1));
                    }
                }
            }
        }
    }

    return triangles;
}

PackedTriangle packTriangle(const dc::Triangle& tri) {
    PackedTriangle packed;
    packed.p[0] = tri.a.x; packed.p[1] = tri.a.y; packed.p[2] = tri.a.z;
    packed.p[3] = tri.b.x; packed.p[4] = tri.b.y; packed.p[5] = tri.b.z;
    packed.p[6] = tri.c.x; packed.p[7] = tri.c.y; packed.p[8] = tri.c.z;
    return packed;
}

dc::Triangle unpackTriangle(const PackedTriangle& tri) {
    return {
        {tri.p[0], tri.p[1], tri.p[2]},
        {tri.p[3], tri.p[4], tri.p[5]},
        {tri.p[6], tri.p[7], tri.p[8]},
    };
}

std::vector<dc::Triangle> gatherTriangles(
    const std::vector<dc::Triangle>& local,
    const Decomp& decomp,
    bool gather) {
    if (!gather) {
        return {};
    }

    std::vector<PackedTriangle> packed_local;
    packed_local.reserve(local.size());
    for (const dc::Triangle& tri : local) {
        packed_local.push_back(packTriangle(tri));
    }

    const int local_bytes = toInt(
        static_cast<std::int64_t>(packed_local.size() * sizeof(PackedTriangle)),
        "triangle gather");
    std::vector<int> counts;
    if (decomp.rank == 0) {
        counts.resize(static_cast<std::size_t>(decomp.size));
    }
    MPI_Gather(&local_bytes,
               1,
               MPI_INT,
               decomp.rank == 0 ? counts.data() : nullptr,
               1,
               MPI_INT,
               0,
               decomp.cart);

    std::vector<int> displs;
    std::vector<PackedTriangle> packed_global;
    if (decomp.rank == 0) {
        displs.resize(static_cast<std::size_t>(decomp.size), 0);
        int total_bytes = 0;
        for (int r = 0; r < decomp.size; ++r) {
            displs[static_cast<std::size_t>(r)] = total_bytes;
            total_bytes += counts[static_cast<std::size_t>(r)];
        }
        packed_global.resize(static_cast<std::size_t>(total_bytes) / sizeof(PackedTriangle));
    }

    MPI_Gatherv(packed_local.empty() ? nullptr : packed_local.data(),
                local_bytes,
                MPI_BYTE,
                decomp.rank == 0 ? packed_global.data() : nullptr,
                decomp.rank == 0 ? counts.data() : nullptr,
                decomp.rank == 0 ? displs.data() : nullptr,
                MPI_BYTE,
                0,
                decomp.cart);

    std::vector<dc::Triangle> global;
    if (decomp.rank == 0) {
        global.reserve(packed_global.size());
        for (const PackedTriangle& tri : packed_global) {
            global.push_back(unpackTriangle(tri));
        }
    }
    return global;
}

void writeObj(const std::string& path, const std::vector<dc::Triangle>& triangles) {
    const std::filesystem::path out_path(path);
    if (out_path.has_parent_path()) {
        std::filesystem::create_directories(out_path.parent_path());
    }
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("failed to open output mesh: " + path);
    }
    out << std::setprecision(17);
    for (const dc::Triangle& tri : triangles) {
        out << "v " << tri.a.x << " " << tri.a.y << " " << tri.a.z << "\n";
        out << "v " << tri.b.x << " " << tri.b.y << " " << tri.b.z << "\n";
        out << "v " << tri.c.x << " " << tri.c.y << " " << tri.c.z << "\n";
    }
    for (std::size_t i = 0; i < triangles.size(); ++i) {
        const std::size_t base = 3 * i + 1;
        out << "f " << base << " " << base + 1 << " " << base + 2 << "\n";
    }
}

TimeStats reduceTime(double local, MPI_Comm comm, int size) {
    TimeStats stats;
    double sum = 0.0;
    MPI_Reduce(&local, &stats.min, 1, MPI_DOUBLE, MPI_MIN, 0, comm);
    MPI_Reduce(&local, &stats.max, 1, MPI_DOUBLE, MPI_MAX, 0, comm);
    MPI_Reduce(&local, &sum, 1, MPI_DOUBLE, MPI_SUM, 0, comm);
    stats.mean = sum / static_cast<double>(size);
    return stats;
}

void appendPhaseCsv(std::ostringstream& row, const TimeStats& stats) {
    row << "," << stats.min << "," << stats.mean << "," << stats.max;
}

std::string csvHeader() {
    const std::vector<std::string> phases{
        "scalar_sampling", "scalar_halo", "qef_interior", "qef_boundary",
        "vertex_exchange", "face_generation", "total"};
    std::ostringstream out;
    out << "field,nx,ny,nz,ranks,px,py,pz,comm";
    for (const std::string& phase : phases) {
        out << "," << phase << "_min," << phase << "_mean," << phase << "_max";
    }
    out << ",bytes_moved,comm_ops,active_cells,fallback_cells,triangles,validation_ok";
    return out.str();
}

void appendMetrics(const std::string& path, const std::string& header, const std::string& row) {
    const std::filesystem::path metrics_path(path);
    if (metrics_path.has_parent_path()) {
        std::filesystem::create_directories(metrics_path.parent_path());
    }
    const bool exists = std::filesystem::exists(metrics_path);
    const bool empty = !exists || std::filesystem::file_size(metrics_path) == 0;
    std::ofstream out(path, std::ios::app);
    if (!out) {
        throw std::runtime_error("failed to open metrics file: " + path);
    }
    if (empty) {
        out << header << "\n";
    }
    out << row << "\n";
}

} // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int world_rank = 0;
    int world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    int exit_code = 0;
    MPI_Comm cart = MPI_COMM_NULL;

    try {
        Options options = parseArgs(argc, argv);
        if (options.grid.nx < 0) {
            usage(world_rank);
            MPI_Finalize();
            return 0;
        }

        int dims[3] = {options.dims[0], options.dims[1], options.dims[2]};
        if (dims[0] == 0 && dims[1] == 0 && dims[2] == 0) {
            MPI_Dims_create(world_size, 3, dims);
        }
        if (dims[0] <= 0 || dims[1] <= 0 || dims[2] <= 0 ||
            dims[0] * dims[1] * dims[2] != world_size) {
            throw std::invalid_argument("px*py*pz must match MPI world size, or leave all three as 0 for auto dims");
        }
        if (dims[0] > options.grid.nx || dims[1] > options.grid.ny || dims[2] > options.grid.nz) {
            throw std::invalid_argument("each Cartesian dimension must be <= the matching grid dimension");
        }

        int periods[3] = {0, 0, 0};
        MPI_Cart_create(MPI_COMM_WORLD, 3, dims, periods, 0, &cart);

        Decomp decomp;
        decomp.cart = cart;
        MPI_Comm_rank(cart, &decomp.rank);
        MPI_Comm_size(cart, &decomp.size);
        decomp.dims = {dims[0], dims[1], dims[2]};
        int coords[3] = {0, 0, 0};
        MPI_Cart_coords(cart, decomp.rank, 3, coords);
        decomp.coords = {coords[0], coords[1], coords[2]};
        decomp.boxes = boxesForCoords(options.grid, decomp.dims, decomp.coords);

        Timings timings;
        Counters counters;
        const double total_start = MPI_Wtime();

        const double sample_start = MPI_Wtime();
        Array3<double> samples(decomp.boxes.ext_samples, 0.0);
        for (int z = decomp.boxes.ext_samples.z0; z < decomp.boxes.ext_samples.z1; ++z) {
            for (int y = decomp.boxes.ext_samples.y0; y < decomp.boxes.ext_samples.y1; ++y) {
                for (int x = decomp.boxes.ext_samples.x0; x < decomp.boxes.ext_samples.x1; ++x) {
                    samples.at(x, y, z) = dc::fieldValue(options.field, dc::samplePosition(options.grid, x, y, z));
                }
            }
        }
        timings.scalar_sampling = MPI_Wtime() - sample_start;

        Array3<PackedVertex> vertices(decomp.boxes.ext_cells, PackedVertex{});

        if (options.comm == "isend") {
            const double comm_start = MPI_Wtime();
            auto exchange = beginIsendExchange(
                decomp,
                options.grid,
                samples,
                decomp.boxes.owned_samples,
                decomp.boxes.ext_samples,
                true);
            const double comm_issue = MPI_Wtime() - comm_start;

            const double interior_start = MPI_Wtime();
            Counters interior = computeOwnedCells(
                vertices, samples, options.grid, options.field, decomp.boxes.owned_cells, false);
            timings.qef_interior = MPI_Wtime() - interior_start;

            const double wait_start = MPI_Wtime();
            finishIsendExchange(exchange, samples);
            timings.scalar_halo = comm_issue + (MPI_Wtime() - wait_start);
            counters.bytes_moved += exchange.bytes;
            counters.comm_ops += exchange.ops;

            const double boundary_start = MPI_Wtime();
            Counters boundary = computeOwnedCells(
                vertices, samples, options.grid, options.field, decomp.boxes.owned_cells, true);
            timings.qef_boundary = MPI_Wtime() - boundary_start;
            counters.active_cells += interior.active_cells + boundary.active_cells;
            counters.fallback_cells += interior.fallback_cells + boundary.fallback_cells;

            const double vertex_start = MPI_Wtime();
            auto vertex_exchange = beginIsendExchange(
                decomp,
                options.grid,
                vertices,
                decomp.boxes.owned_cells,
                decomp.boxes.ext_cells,
                false);
            finishIsendExchange(vertex_exchange, vertices);
            timings.vertex_exchange = MPI_Wtime() - vertex_start;
            counters.bytes_moved += vertex_exchange.bytes;
            counters.comm_ops += vertex_exchange.ops;
        } else {
            std::vector<double> owned_samples = packOwnedFlat(samples, decomp.boxes.owned_samples);
            MPI_Win sample_win = MPI_WIN_NULL;
            MPI_Win_create(owned_samples.data(),
                           static_cast<MPI_Aint>(owned_samples.size() * sizeof(double)),
                           1,
                           MPI_INFO_NULL,
                           decomp.cart,
                           &sample_win);

            const double comm_start = MPI_Wtime();
            MPI_Win_lock_all(0, sample_win);
            Counters scalar_rma = rmaGetExchange(
                decomp,
                options.grid,
                sample_win,
                samples,
                decomp.boxes.ext_samples,
                true);
            const double comm_issue = MPI_Wtime() - comm_start;

            const double interior_start = MPI_Wtime();
            Counters interior = computeOwnedCells(
                vertices, samples, options.grid, options.field, decomp.boxes.owned_cells, false);
            timings.qef_interior = MPI_Wtime() - interior_start;

            const double wait_start = MPI_Wtime();
            MPI_Win_flush_all(sample_win);
            MPI_Win_unlock_all(sample_win);
            MPI_Win_free(&sample_win);
            timings.scalar_halo = comm_issue + (MPI_Wtime() - wait_start);
            counters.bytes_moved += scalar_rma.bytes_moved;
            counters.comm_ops += scalar_rma.comm_ops;

            const double boundary_start = MPI_Wtime();
            Counters boundary = computeOwnedCells(
                vertices, samples, options.grid, options.field, decomp.boxes.owned_cells, true);
            timings.qef_boundary = MPI_Wtime() - boundary_start;
            counters.active_cells += interior.active_cells + boundary.active_cells;
            counters.fallback_cells += interior.fallback_cells + boundary.fallback_cells;

            const double vertex_start = MPI_Wtime();
            std::vector<PackedVertex> owned_vertices = packOwnedFlat(vertices, decomp.boxes.owned_cells);
            MPI_Win vertex_win = MPI_WIN_NULL;
            MPI_Win_create(owned_vertices.data(),
                           static_cast<MPI_Aint>(owned_vertices.size() * sizeof(PackedVertex)),
                           1,
                           MPI_INFO_NULL,
                           decomp.cart,
                           &vertex_win);
            MPI_Win_lock_all(0, vertex_win);
            Counters vertex_rma = rmaGetExchange(
                decomp,
                options.grid,
                vertex_win,
                vertices,
                decomp.boxes.ext_cells,
                false);
            MPI_Win_flush_all(vertex_win);
            MPI_Win_unlock_all(vertex_win);
            MPI_Win_free(&vertex_win);
            timings.vertex_exchange = MPI_Wtime() - vertex_start;
            counters.bytes_moved += vertex_rma.bytes_moved;
            counters.comm_ops += vertex_rma.comm_ops;
        }

        const double face_start = MPI_Wtime();
        std::vector<dc::Triangle> local_triangles = generateDistributedFaces(decomp, options.grid, samples, vertices);
        timings.face_generation = MPI_Wtime() - face_start;
        counters.triangles = static_cast<long long>(local_triangles.size());

        timings.total = MPI_Wtime() - total_start;

        const bool need_global_mesh = options.validate || !options.output.empty();
        std::vector<dc::Triangle> global_triangles = gatherTriangles(local_triangles, decomp, need_global_mesh);

        int validation_ok = 1;
        if (decomp.rank == 0 && options.validate) {
            const dc::MeshValidation validation = dc::validateMesh(global_triangles, 1e-7);
            validation_ok = validation.ok ? 1 : 0;
            const long long serial_reference_limit =
                128ll * 128ll * 128ll;
            const long long total_cells =
                static_cast<long long>(options.grid.nx) *
                static_cast<long long>(options.grid.ny) *
                static_cast<long long>(options.grid.nz);
            if (world_size == 1 && total_cells <= serial_reference_limit) {
                const dc::Mesh serial = dc::generateSerialMesh(options.grid, options.field);
                if (serial.triangles.size() != global_triangles.size() ||
                    static_cast<long long>(serial.active_cells) != counters.active_cells) {
                    validation_ok = 0;
                    std::cerr << "serial reference mismatch: serial_triangles="
                              << serial.triangles.size() << " mpi_triangles="
                              << global_triangles.size() << " serial_active="
                              << serial.active_cells << " mpi_active="
                              << counters.active_cells << "\n";
                }
            }
            std::cerr << "validation: " << validation.summary << "\n";
        }
        MPI_Bcast(&validation_ok, 1, MPI_INT, 0, decomp.cart);

        if (decomp.rank == 0 && !options.output.empty()) {
            writeObj(options.output, global_triangles);
        }

        TimeStats sampling_stats = reduceTime(timings.scalar_sampling, decomp.cart, decomp.size);
        TimeStats halo_stats = reduceTime(timings.scalar_halo, decomp.cart, decomp.size);
        TimeStats interior_stats = reduceTime(timings.qef_interior, decomp.cart, decomp.size);
        TimeStats boundary_stats = reduceTime(timings.qef_boundary, decomp.cart, decomp.size);
        TimeStats vertex_stats = reduceTime(timings.vertex_exchange, decomp.cart, decomp.size);
        TimeStats face_stats = reduceTime(timings.face_generation, decomp.cart, decomp.size);
        TimeStats total_stats = reduceTime(timings.total, decomp.cart, decomp.size);

        long long global_bytes = 0;
        long long global_ops = 0;
        long long global_active = 0;
        long long global_fallback = 0;
        long long global_triangle_count = 0;
        MPI_Reduce(&counters.bytes_moved, &global_bytes, 1, MPI_LONG_LONG, MPI_SUM, 0, decomp.cart);
        MPI_Reduce(&counters.comm_ops, &global_ops, 1, MPI_LONG_LONG, MPI_SUM, 0, decomp.cart);
        MPI_Reduce(&counters.active_cells, &global_active, 1, MPI_LONG_LONG, MPI_SUM, 0, decomp.cart);
        MPI_Reduce(&counters.fallback_cells, &global_fallback, 1, MPI_LONG_LONG, MPI_SUM, 0, decomp.cart);
        MPI_Reduce(&counters.triangles, &global_triangle_count, 1, MPI_LONG_LONG, MPI_SUM, 0, decomp.cart);

        if (decomp.rank == 0) {
            std::ostringstream row;
            row << std::setprecision(10)
                << dc::fieldName(options.field)
                << "," << options.grid.nx
                << "," << options.grid.ny
                << "," << options.grid.nz
                << "," << decomp.size
                << "," << decomp.dims[0]
                << "," << decomp.dims[1]
                << "," << decomp.dims[2]
                << "," << options.comm;
            appendPhaseCsv(row, sampling_stats);
            appendPhaseCsv(row, halo_stats);
            appendPhaseCsv(row, interior_stats);
            appendPhaseCsv(row, boundary_stats);
            appendPhaseCsv(row, vertex_stats);
            appendPhaseCsv(row, face_stats);
            appendPhaseCsv(row, total_stats);
            row << "," << global_bytes
                << "," << global_ops
                << "," << global_active
                << "," << global_fallback
                << "," << global_triangle_count
                << "," << validation_ok;

            const std::string header = csvHeader();
            std::cout << header << "\n" << row.str() << "\n";
            if (!options.metrics.empty()) {
                appendMetrics(options.metrics, header, row.str());
            }
        }
    } catch (const std::exception& e) {
        if (world_rank == 0) {
            std::cerr << "error: " << e.what() << "\n";
            usage(world_rank);
        }
        exit_code = 1;
    }

    if (cart != MPI_COMM_NULL) {
        MPI_Comm_free(&cart);
    }
    MPI_Finalize();
    return exit_code;
}
