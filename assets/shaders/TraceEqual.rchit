#version 460
#extension GL_EXT_ray_tracing : require

layout(location = 0) rayPayloadInEXT vec3 Observation;
hitAttributeEXT vec2 ReportAttribute;

void main()
{
    Observation.y = ReportAttribute.x;
    Observation.z = float(gl_HitKindEXT) * 0.25;
}
