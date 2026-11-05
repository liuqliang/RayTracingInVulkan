
struct RayPayload
{
	vec4 ColorAndDistance; // rgb + t
	vec4 ScatterDirection; // xyz + w (is scatter needed)
	vec3 SurfaceNormal;
	uint RandomSeed;
#ifdef ISPASS_STAGE_TIMING
    uvec2 StageEntry;
    uvec2 StageExit;
#endif
};

#ifdef ISPASS_STAGE_TIMING
#define ISPASS_PAYLOAD_EXTRA , uvec2(0), uvec2(0)
#else
#define ISPASS_PAYLOAD_EXTRA
#endif
