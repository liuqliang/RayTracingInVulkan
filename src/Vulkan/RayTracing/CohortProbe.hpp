#pragma once

#include <cstdint>

namespace Vulkan::RayTracing
{
	inline constexpr std::uint32_t CohortProbeTraceFirstShaderType = 26;
	inline constexpr std::uint32_t CohortProbeWorkFirstShaderType = 27;
	inline constexpr std::uint32_t CohortProbeWidth = 32;
	inline constexpr std::uint32_t CohortProbeRows = 4;

	inline constexpr bool IsCohortProbeShaderType(const std::uint32_t shaderType)
	{
		return shaderType == CohortProbeTraceFirstShaderType ||
			shaderType == CohortProbeWorkFirstShaderType;
	}
}
