#!/usr/bin/env python3
"""Exercise both real OBJ loaders, including mixed missing corner attributes."""
import argparse
import os
import pathlib
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--dependencies", type=pathlib.Path, required=True,
                    help="vcpkg installed/x64-linux with include/ and lib/")
parser.add_argument("--build-dir", type=pathlib.Path, required=True)
parser.add_argument("--sanitize", action="store_true")
args = parser.parse_args()
root = pathlib.Path(__file__).resolve().parents[2]
args.build_dir.mkdir(parents=True, exist_ok=True)
binary = args.build_dir.resolve() / "obj-attributes"
sources = [root / "src" / name for name in (
    "Assets/Model.cpp", "Assets/Texture.cpp", "Utilities/Console.cpp",
    "Utilities/StbImage.cpp")]
command = [os.environ.get("CXX", "c++"), "-std=c++17", "-O1", "-g",
           "-ffunction-sections", "-fdata-sections", "-I", str(root / "src"),
           "-isystem", str(args.dependencies.resolve() / "include")]
if args.sanitize:
    command += ["-fsanitize=address,undefined", "-fno-omit-frame-pointer"]
command += [str(root / "tests/obj_attributes/test.cpp"), *map(str, sources),
            str(args.dependencies.resolve() / "lib/libtinyobjloader.a"),
            "-Wl,--gc-sections", "-ldl", "-o", str(binary)]
subprocess.run(command, check=True)
for fixture in ("mixed.obj", "mixed_uv.obj"):
    for mode in ("plain", "materials"):
        subprocess.run([str(binary), str(root / "tests/obj_attributes" / fixture), mode],
                       check=True)
print("Both OBJ loader overloads passed.")
