#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="${ROOT}/build"
BIN="${BUILD}/dc_mpi"
METRICS="${METRICS:-${ROOT}/output/metrics/validation.csv}"
MESH_DIR="${ROOT}/output/meshes"
MPIRUN="${MPIRUN:-mpirun}"
MPIRUN_ARGS="${MPIRUN_ARGS:---mca btl self,tcp}"

if ! command -v mpirun >/dev/null 2>&1; then
  echo "mpirun was not found. Install OpenMPI or MPICH, then rerun this script." >&2
  exit 1
fi

cmake -S "${ROOT}" -B "${BUILD}" -DDC_ENABLE_MPI=ON -DCMAKE_BUILD_TYPE=Release
cmake --build "${BUILD}" --target dc_unit_tests dc_mpi
ctest --test-dir "${BUILD}" --output-on-failure

mkdir -p "${MESH_DIR}" "$(dirname "${METRICS}")"
: > "${METRICS}"

run_case() {
  local ranks="$1"
  local px="$2"
  local py="$3"
  local pz="$4"
  local n="$5"
  local field="$6"
  local comm="$7"
  local mesh="${MESH_DIR}/${field}_${n}_${comm}_${ranks}r.obj"

  # shellcheck disable=SC2086
  "${MPIRUN}" ${MPIRUN_ARGS} -np "${ranks}" "${BIN}" \
    --nx "${n}" --ny "${n}" --nz "${n}" \
    --field "${field}" \
    --comm "${comm}" \
    --px "${px}" --py "${py}" --pz "${pz}" \
    --output "${mesh}" \
    --metrics "${METRICS}" \
    --validate
}

for field in sphere torus csg_box; do
  run_case 1 1 1 1 32 "${field}" isend
  run_case 2 2 1 1 32 "${field}" isend
  run_case 4 2 2 1 32 "${field}" isend
  run_case 4 2 2 1 32 "${field}" rma
done

echo "Validation metrics written to ${METRICS}"
