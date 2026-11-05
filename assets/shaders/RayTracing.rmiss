#version 460
#ifdef ISPASS_STAGE_TIMING
#extension GL_EXT_shader_realtime_clock : require
#endif
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_ray_tracing : require
#include "RayPayload.glsl"
#include "UniformBufferObject.glsl"

layout(binding = 3) readonly uniform UniformBufferObjectStruct { UniformBufferObject Camera; };

layout(location = 0) rayPayloadInEXT RayPayload Ray;

void main()
{
#ifdef ISPASS_STAGE_TIMING
    const uvec2 stageEntry = clockRealtime2x32EXT();
#endif
	if (Camera.HasSky)
	{
		// Sky color
		const float t = 0.5*(normalize(gl_WorldRayDirectionEXT).y + 1);
		const vec3 skyColor = mix(vec3(1.0), vec3(0.5, 0.7, 1.0), t);

		Ray.ColorAndDistance = vec4(skyColor, -1);
	}
	else
	{
		Ray.ColorAndDistance = vec4(0, 0, 0, -1);
	}
#ifdef ISPASS_STAGE_TIMING
    Ray.StageEntry = stageEntry;
    Ray.StageExit = clockRealtime2x32EXT();
#endif
}
