#version 460
#extension GL_EXT_ray_tracing : require
#extension GL_EXT_shader_realtime_clock : require
#extension GL_NV_shader_sm_builtins : require

struct CohortProbePayload
{
    uint RecordIndex;
};

layout(binding = 2, rgba32f) writeonly uniform image2D OutputImage;
layout(location = 0) rayPayloadInEXT CohortProbePayload Probe;

void main()
{
    const uvec2 boundaryTime = clockRealtime2x32EXT();
    const uint packedSmWarp = (gl_SMIDNV & 0xffffu) |
        ((gl_WarpIDNV & 0xffffu) << 16u);
    imageStore(OutputImage, ivec2(Probe.RecordIndex, 2),
               uintBitsToFloat(uvec4(boundaryTime, 1u, packedSmWarp)));
}
