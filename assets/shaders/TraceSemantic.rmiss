#version 460
#extension GL_EXT_ray_tracing : require

layout(location = 0) rayPayloadInEXT vec3 Observation;

void main()
{
    Observation = vec3(1.0, 0.0, 1.0);
}
