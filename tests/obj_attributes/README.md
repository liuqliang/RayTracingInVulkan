# Mixed OBJ corner attributes

The tests call both real `Model::LoadModel` overloads. Each fixture mixes
corners that have texture coordinates with corners whose texture index is
missing. `mixed.obj` also omits normals on the first triangle. The global
attribute arrays are nonempty, which used to cause negative-index reads.

The assertions check the original zero defaults for missing attributes, valid
index-zero attributes, the existing V-coordinate flip, geometry, material
index, and vertex deduplication. Before the repair these fixtures reproduce
heap-buffer-overflow with AddressSanitizer.

Run from this repository with the existing vcpkg dependencies:

```sh
python3 tests/obj_attributes/run.py \
  --dependencies /path/to/vcpkg/installed/x64-linux \
  --build-dir /tmp/obj-attributes --sanitize
```

The build uses the repository's model, texture and console sources and the
installed tinyobjloader library; it requires no GPU or Vulkan device. Vulkan,
GLM, Boost and stb headers must be available with those dependencies.
