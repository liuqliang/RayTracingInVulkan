#extension GL_EXT_ray_tracing : require
#extension GL_EXT_shader_realtime_clock : require
#extension GL_ARB_shader_clock : require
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

void TraceGroupA(out uvec2 beginTime, out uvec2 endTime,
                 out uvec2 subgroupBeginTime, out uvec2 subgroupEndTime)
{
    const vec4 origin = Camera.ModelViewInverse * vec4(0.0, 0.0, 0.0, 1.0);
    const vec4 target = Camera.ProjectionInverse * vec4(0.0, 0.0, 1.0, 1.0);
    const vec4 direction = Camera.ModelViewInverse * vec4(normalize(target.xyz), 0.0);

    Probe.RecordIndex = gl_LaunchIDEXT.x;
    beginTime = clockRealtime2x32EXT();
    subgroupBeginTime = clock2x32ARB();
    traceRayEXT(Scene, gl_RayFlagsOpaqueEXT, 0xff,
                0, 0, 0, origin.xyz, 0.001, direction.xyz, 10000.0, 0);
    subgroupEndTime = clock2x32ARB();
    endTime = clockRealtime2x32EXT();
}

void TraceGroupB(out uvec2 beginTime, out uvec2 endTime,
                 out uvec2 subgroupBeginTime, out uvec2 subgroupEndTime)
{
    const vec4 origin = Camera.ModelViewInverse * vec4(0.0, 0.0, 0.0, 1.0);
    const vec4 target = Camera.ProjectionInverse * vec4(0.0, 0.0, 1.0, 1.0);
    const vec4 direction = Camera.ModelViewInverse * vec4(normalize(target.xyz), 0.0);

    Probe.RecordIndex = gl_LaunchIDEXT.x;
    beginTime = clockRealtime2x32EXT();
    subgroupBeginTime = clock2x32ARB();
    traceRayEXT(Scene, gl_RayFlagsOpaqueEXT, 0xff,
                0, 0, 0, origin.xyz, 0.001, direction.xyz, 10000.0, 0);
    subgroupEndTime = clock2x32ARB();
    endTime = clockRealtime2x32EXT();
}

void main()
{
    const uint lane = gl_SubgroupInvocationID;
    const uint groupALaneCount = clamp(Camera.NumberOfShadows, 1u, 31u);
    const bool isGroupA = lane < groupALaneCount;
    const uint raygenSm = gl_SMIDNV;
    const uint raygenWarp = gl_WarpIDNV;

    uvec2 beginTime = uvec2(0u);
    uvec2 endTime = uvec2(0u);
    uvec2 subgroupBeginTime = uvec2(0u);
    uvec2 subgroupEndTime = uvec2(0u);

#if COHORT_PROBE_GROUP_A_FIRST
    if (isGroupA)
    {
        TraceGroupA(beginTime, endTime, subgroupBeginTime, subgroupEndTime);
    }
    else
    {
        TraceGroupB(beginTime, endTime, subgroupBeginTime, subgroupEndTime);
    }
#else
    if (!isGroupA)
    {
        TraceGroupB(beginTime, endTime, subgroupBeginTime, subgroupEndTime);
    }
    else
    {
        TraceGroupA(beginTime, endTime, subgroupBeginTime, subgroupEndTime);
    }
#endif

    const uint packedWarp = raygenWarp & 0xffffu;
    imageStore(OutputImage, ivec2(gl_LaunchIDEXT.x, 0),
               uintBitsToFloat(uvec4(beginTime, endTime)));
    imageStore(OutputImage, ivec2(gl_LaunchIDEXT.x, 1),
               uintBitsToFloat(uvec4(lane, isGroupA ? 1u : 2u,
                                     raygenSm, packedWarp)));
    imageStore(OutputImage, ivec2(gl_LaunchIDEXT.x, 3),
               uintBitsToFloat(uvec4(subgroupBeginTime, subgroupEndTime)));
}
