#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="${ROOT}/build"
BIN="${BUILD}/dc_mpi"
N="${N:-128}"
REPEATS="${REPEATS:-5}"
RANKS="${RANKS:-1 2 4 8}"
FIELDS="${FIELDS:-sphere torus csg_box}"
COMM_MODES="${COMM_MODES:-isend rma}"
METRICS="${METRICS:-${ROOT}/output/metrics/scaling.csv}"
MPIRUN="${MPIRUN:-mpirun}"
MPIRUN_ARGS="${MPIRUN_ARGS:---mca btl self,tcp}"

if ! command -v mpirun >/dev/null 2>&1; then
  echo "mpirun was not found. Install OpenMPI or MPICH, then rerun this script." >&2
  exit 1
fi

cmake -S "${ROOT}" -B "${BUILD}" -DDC_ENABLE_MPI=ON -DCMAKE_BUILD_TYPE=Release
cmake --build "${BUILD}" --target dc_mpi
mkdir -p "$(dirname "${METRICS}")"
: > "${METRICS}"

dims_for_rank() {
  case "$1" in
    1) echo "1 1 1" ;;
    2) echo "2 1 1" ;;
    4) echo "2 2 1" ;;
    8) echo "2 2 2" ;;
    16) echo "4 2 2" ;;
    *) echo "Unsupported rank count $1. Add a Cartesian decomposition in scripts/run_scaling.sh." >&2; return 1 ;;
  esac
}

for field in ${FIELDS}; do
  for comm in ${COMM_MODES}; do
    for ranks in ${RANKS}; do
      read -r px py pz < <(dims_for_rank "${ranks}")
      for repeat in $(seq 1 "${REPEATS}"); do
        echo "field=${field} comm=${comm} ranks=${ranks} repeat=${repeat}/${REPEATS}"
        # shellcheck disable=SC2086
        "${MPIRUN}" ${MPIRUN_ARGS} -np "${ranks}" "${BIN}" \
          --nx "${N}" --ny "${N}" --nz "${N}" \
          --field "${field}" \
          --comm "${comm}" \
          --px "${px}" --py "${py}" --pz "${pz}" \
          --metrics "${METRICS}" \
          --validate
      done
    done
  done
done

echo "Scaling metrics written to ${METRICS}"
