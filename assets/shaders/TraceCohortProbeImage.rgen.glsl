#extension GL_EXT_ray_tracing : require
#extension GL_KHR_shader_subgroup_basic : require
#if IMAGE_PROBE_INSTRUMENTED
#extension GL_EXT_shader_realtime_clock : require
#extension GL_ARB_shader_clock : require
#extension GL_NV_shader_sm_builtins : require
#endif
#include "UniformBufferObject.glsl"
struct ImageProbePayload {
    vec4 result;
#if IMAGE_PROBE_INSTRUMENTED
    uvec2 boundary;
    uint location;
#endif
};
layout(binding = 0, set = 0) uniform accelerationStructureEXT Scene;
layout(binding = 1, rgba32f) writeonly uniform image2D DiagnosticImage;
layout(binding = 2, rgba32f) writeonly uniform image2D OutputImage;
layout(binding = 3) readonly uniform UniformBufferObjectStruct { UniformBufferObject Camera; };
layout(location = 0) rayPayloadEXT ImageProbePayload Probe;
vec3 rayDirection()
{
    // bounces=0 is the same-ray scaling control; bounces=1 covers the viewport.
    vec2 ndc = Camera.NumberOfBounces == 0u ? vec2(0.0) :
        (vec2(gl_LaunchIDEXT.xy) + vec2(0.5)) / vec2(gl_LaunchSizeEXT.xy) * 2.0 - 1.0;
    vec4 target = Camera.ProjectionInverse * vec4(ndc, 1.0, 1.0);
    return (Camera.ModelViewInverse * vec4(normalize(target.xyz), 0.0)).xyz;
}
void TraceGroupA()
{
    vec3 origin = (Camera.ModelViewInverse * vec4(0, 0, 0, 1)).xyz;
    vec3 direction = rayDirection();
#if IMAGE_PROBE_INSTRUMENTED
    uvec2 begin = clockRealtime2x32EXT();
    uvec2 subBegin = clock2x32ARB();
    uint location = gl_SMIDNV ^ gl_WarpIDNV;
#endif
    traceRayEXT(Scene, gl_RayFlagsOpaqueEXT, 0xff, 0, 0, 0,
                origin, 0.001, direction, 10000.0, 0);
#if IMAGE_PROBE_INSTRUMENTED
    uvec2 subEnd = clock2x32ARB();
    uvec2 end = clockRealtime2x32EXT();
    imageStore(DiagnosticImage, ivec2(gl_LaunchIDEXT.xy),
        uintBitsToFloat(uvec4(begin ^ end ^ Probe.boundary,
                             subBegin ^ subEnd ^ uvec2(location, Probe.location))));
#endif
}
void TraceGroupB()
{
    vec3 origin = (Camera.ModelViewInverse * vec4(0, 0, 0, 1)).xyz;
    vec3 direction = rayDirection();
#if IMAGE_PROBE_INSTRUMENTED
    uvec2 begin = clockRealtime2x32EXT();
    uvec2 subBegin = clock2x32ARB();
    uint location = gl_SMIDNV ^ gl_WarpIDNV;
#endif
    traceRayEXT(Scene, gl_RayFlagsOpaqueEXT, 0xff, 0, 0, 0,
                origin, 0.001, direction, 10000.0, 0);
#if IMAGE_PROBE_INSTRUMENTED
    uvec2 subEnd = clock2x32ARB();
    uvec2 end = clockRealtime2x32EXT();
    imageStore(DiagnosticImage, ivec2(gl_LaunchIDEXT.xy),
        uintBitsToFloat(uvec4(begin ^ end ^ Probe.boundary,
                             subBegin ^ subEnd ^ uvec2(location, Probe.location))));
#endif
}
void main()
{
#if IMAGE_PROBE_COMMON
    TraceGroupA();
#else
    if (gl_SubgroupInvocationID < Camera.NumberOfShadows) TraceGroupA();
    else TraceGroupB();
#endif
    imageStore(OutputImage, ivec2(gl_LaunchIDEXT.xy), Probe.result);
}
