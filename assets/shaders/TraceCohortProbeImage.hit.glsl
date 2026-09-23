#extension GL_EXT_ray_tracing : require
#if IMAGE_PROBE_INSTRUMENTED
#extension GL_EXT_shader_realtime_clock : require
#extension GL_NV_shader_sm_builtins : require
#endif
struct ImageProbePayload {
    vec4 result;
#if IMAGE_PROBE_INSTRUMENTED
    uvec2 boundary;
    uint location;
#endif
};
layout(location = 0) rayPayloadInEXT ImageProbePayload Probe;
void main()
{
#if IMAGE_PROBE_INSTRUMENTED
    Probe.boundary = clockRealtime2x32EXT();
    Probe.location = gl_SMIDNV ^ gl_WarpIDNV;
#endif
#if IMAGE_PROBE_MISS
    Probe.result = vec4(-1.0, 0.0, 0.0, 1.0);
#else
    Probe.result = vec4(gl_HitTEXT, float(gl_PrimitiveID + 1), float(gl_InstanceID + 1), 2.0);
#endif
}
