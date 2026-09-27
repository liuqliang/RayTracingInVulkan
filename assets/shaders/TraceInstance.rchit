#version 460
#extension GL_EXT_ray_tracing : require

layout(location = 0) rayPayloadInEXT vec3 Observation;
hitAttributeEXT vec2 Attribute;

void main()
{
    Observation.z = float(gl_InstanceCustomIndexEXT + 1u) * 0.25;
}
