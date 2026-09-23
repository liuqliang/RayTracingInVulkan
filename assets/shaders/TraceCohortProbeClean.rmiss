#version 460
#extension GL_EXT_ray_tracing : require
struct CohortProbePayload { uint RecordIndex; };
layout(binding = 2, rgba32f) writeonly uniform image2D OutputImage;
layout(location = 0) rayPayloadInEXT CohortProbePayload Probe;
void main()
{
    imageStore(OutputImage, ivec2(Probe.RecordIndex, 2),
               uintBitsToFloat(uvec4(0u, 0u, 1u, 0u)));
    Probe.RecordIndex += 2048u;
}
