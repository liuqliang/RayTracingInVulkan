#extension GL_EXT_ray_tracing : require
#extension GL_EXT_shader_realtime_clock : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_NV_shader_sm_builtins : require

#include "UniformBufferObject.glsl"

struct CohortProbePayload
{
    uint RecordIndex;
};

layout(binding = 0, set = 0) uniform accelerationStructureEXT Scene;
layout(binding = 2, rgba32f) writeonly uniform image2D OutputImage;
layout(binding = 3) readonly uniform UniformBufferObjectStruct { UniformBufferObject Camera; };
layout(location = 0) rayPayloadEXT CohortProbePayload Probe;

uint RunWorkSegment(uint value, uint segment)
{
    const uint rounds = max(Camera.NumberOfBounces, 1u) * 64u;
    for (uint i = 0u; i < rounds; ++i)
    {
        value = value * 1664525u + 1013904223u + segment;
        value ^= value >> ((i & 7u) + 1u);
        value = (value << 5u) | (value >> 27u);
    }
    return value;
}

void RunTrace(out uvec2 beginTime, out uvec2 endTime)
{
    const vec4 origin = Camera.ModelViewInverse * vec4(0.0, 0.0, 0.0, 1.0);
    const vec4 target = Camera.ProjectionInverse * vec4(0.0, 0.0, 1.0, 1.0);
    const vec4 direction = Camera.ModelViewInverse * vec4(normalize(target.xyz), 0.0);

    Probe.RecordIndex = gl_LaunchIDEXT.x;
    beginTime = clockRealtime2x32EXT();
    traceRayEXT(Scene, gl_RayFlagsOpaqueEXT, 0xff,
                0, 0, 0, origin.xyz, 0.001, direction.xyz, 10000.0, 0);
    endTime = clockRealtime2x32EXT();
}

void RunWork(out uvec2 beginTime, out uvec2 middleTime0,
             out uvec2 middleTime1, out uvec2 endTime,
             out uint checksum)
{
    checksum = 0x9e3779b9u ^ gl_SubgroupInvocationID;
    beginTime = clockRealtime2x32EXT();
    checksum = RunWorkSegment(checksum, 1u);
    middleTime0 = clockRealtime2x32EXT();
    checksum = RunWorkSegment(checksum, 2u);
    middleTime1 = clockRealtime2x32EXT();
    checksum = RunWorkSegment(checksum, 3u);
    endTime = clockRealtime2x32EXT();
}

void main()
{
    const uint lane = gl_SubgroupInvocationID;
    const uint traceLaneCount = clamp(Camera.NumberOfShadows, 1u, 31u);
    const bool isTraceLane = lane < traceLaneCount;
    const uint raygenSm = gl_SMIDNV;
    const uint raygenWarp = gl_WarpIDNV;

    uvec2 beginTime = uvec2(0u);
    uvec2 middleTime0 = uvec2(0u);
    uvec2 middleTime1 = uvec2(0u);
    uvec2 endTime = uvec2(0u);
    uint checksum = 0u;

#if COHORT_PROBE_TRACE_FIRST
    if (isTraceLane)
    {
        RunTrace(beginTime, endTime);
    }
    else
    {
        RunWork(beginTime, middleTime0, middleTime1, endTime, checksum);
        imageStore(OutputImage, ivec2(gl_LaunchIDEXT.x, 2), vec4(0.0));
    }
#else
    if (!isTraceLane)
    {
        RunWork(beginTime, middleTime0, middleTime1, endTime, checksum);
        imageStore(OutputImage, ivec2(gl_LaunchIDEXT.x, 2), vec4(0.0));
    }
    else
    {
        RunTrace(beginTime, endTime);
    }
#endif

    const uint packedWarpChecksum = (raygenWarp & 0xffffu) |
        ((checksum & 0xffffu) << 16u);
    imageStore(OutputImage, ivec2(gl_LaunchIDEXT.x, 0),
               uintBitsToFloat(uvec4(beginTime, endTime)));
    imageStore(OutputImage, ivec2(gl_LaunchIDEXT.x, 1),
               uintBitsToFloat(uvec4(lane, isTraceLane ? 1u : 0u,
                                     raygenSm, packedWarpChecksum)));
    imageStore(OutputImage, ivec2(gl_LaunchIDEXT.x, 3),
               uintBitsToFloat(uvec4(middleTime0, middleTime1)));
}
