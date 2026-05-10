#!/usr/bin/env python3
import argparse
import pathlib
import shlex
import subprocess
import sys


def rank_dims():
    return [
        (1, (1, 1, 1)),
        (2, (2, 1, 1)),
        (4, (2, 2, 1)),
        (8, (2, 2, 2)),
    ]


def load_obj_triangles(path, eps):
    vertices = []
    faces = set()
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("v "):
                _, x, y, z = line.split()
                vertices.append((float(x), float(y), float(z)))
            elif line.startswith("f "):
                parts = line.split()[1:]
                coords = []
                for part in parts:
                    index = int(part.split("/")[0]) - 1
                    coords.append(tuple(round(v / eps) for v in vertices[index]))
                faces.add(tuple(sorted(coords)))
    return faces


def run_case(args, ranks, dims, out_dir):
    px, py, pz = dims
    mesh = out_dir / f"{args.field}_{args.comm}_{args.n}_{ranks}r.obj"
    cmd = [
        *shlex.split(args.mpirun),
        "-np",
        str(ranks),
        args.exe,
        "--nx",
        str(args.n),
        "--ny",
        str(args.n),
        "--nz",
        str(args.n),
        "--field",
        args.field,
        "--comm",
        args.comm,
        "--px",
        str(px),
        "--py",
        str(py),
        "--pz",
        str(pz),
        "--output",
        str(mesh),
        "--validate",
    ]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    return mesh


def main():
    parser = argparse.ArgumentParser(description="Compare generated meshes across MPI partitions.")
    parser.add_argument("--exe", default="build/dc_mpi")
    parser.add_argument("--mpirun", default="mpirun --mca btl self,tcp")
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--field", choices=["sphere", "torus", "csg_box"], default="sphere")
    parser.add_argument("--comm", choices=["isend", "rma"], default="isend")
    parser.add_argument("--eps", type=float, default=1e-7)
    parser.add_argument("--out-dir", default="output/meshes/partition_invariance")
    args = parser.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    reference = None
    reference_ranks = None
    for ranks, dims in rank_dims():
        mesh = run_case(args, ranks, dims, out_dir)
        faces = load_obj_triangles(mesh, args.eps)
        if reference is None:
            reference = faces
            reference_ranks = ranks
            print(f"reference ranks={ranks} triangles={len(faces)}")
            continue
        if faces != reference:
            missing = len(reference - faces)
            extra = len(faces - reference)
            print(
                f"partition mismatch: reference_ranks={reference_ranks} ranks={ranks} "
                f"missing={missing} extra={extra}",
                file=sys.stderr,
            )
            return 1
        print(f"ranks={ranks} matches reference triangles={len(faces)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
