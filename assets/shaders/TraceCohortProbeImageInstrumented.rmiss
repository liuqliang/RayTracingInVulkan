#version 460
#extension GL_GOOGLE_include_directive : require
#define IMAGE_PROBE_INSTRUMENTED 1
#define IMAGE_PROBE_MISS 1
#include "TraceCohortProbeImage.hit.glsl"
