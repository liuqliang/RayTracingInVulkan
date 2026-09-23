#extension GL_EXT_ray_tracing : require
#extension GL_KHR_shader_subgroup_basic : require
#include "UniformBufferObject.glsl"
struct CohortProbePayload { uint RecordIndex; };
layout(binding = 0, set = 0) uniform accelerationStructureEXT Scene;
layout(binding = 2, rgba32f) writeonly uniform image2D OutputImage;
layout(binding = 3) readonly uniform UniformBufferObjectStruct { UniformBufferObject Camera; };
layout(location = 0) rayPayloadEXT CohortProbePayload Probe;

// Deliberately equivalent bodies: test whether the driver merges duplicate sites.
void TraceGroupA()
{
    const vec4 origin = Camera.ModelViewInverse * vec4(0.0, 0.0, 0.0, 1.0);
    const vec4 target = Camera.ProjectionInverse * vec4(0.0, 0.0, 1.0, 1.0);
    const vec4 direction = Camera.ModelViewInverse * vec4(normalize(target.xyz), 0.0);
    Probe.RecordIndex = gl_LaunchIDEXT.x;
    traceRayEXT(Scene, gl_RayFlagsOpaqueEXT, 0xff,
                0, 0, 0, origin.xyz, 0.001, direction.xyz, 10000.0, 0);
}
void TraceGroupB()
{
    const vec4 origin = Camera.ModelViewInverse * vec4(0.0, 0.0, 0.0, 1.0);
    const vec4 target = Camera.ProjectionInverse * vec4(0.0, 0.0, 1.0, 1.0);
    const vec4 direction = Camera.ModelViewInverse * vec4(normalize(target.xyz), 0.0);
    Probe.RecordIndex = gl_LaunchIDEXT.x;
    traceRayEXT(Scene, gl_RayFlagsOpaqueEXT, 0xff,
                0, 0, 0, origin.xyz, 0.001, direction.xyz, 10000.0, 0);
}
void main()
{
    const uint lane = gl_SubgroupInvocationID;
    const bool isGroupA = lane < clamp(Camera.NumberOfShadows, 1u, 31u);
#if COHORT_PROBE_COMMON_CALL
    TraceGroupA();
#else
    if (isGroupA) TraceGroupA();
    else TraceGroupB();
#endif
    // Observable payload result, no clocks or SM/warp identity instrumentation.
    imageStore(OutputImage, ivec2(gl_LaunchIDEXT.x, 0),
               uintBitsToFloat(uvec4(Probe.RecordIndex, 0u, 0u, 0u)));
    imageStore(OutputImage, ivec2(gl_LaunchIDEXT.x, 1),
               uintBitsToFloat(uvec4(lane, isGroupA ? 1u : 2u, 0u, 0u)));
    imageStore(OutputImage, ivec2(gl_LaunchIDEXT.x, 3), vec4(0.0));
}
