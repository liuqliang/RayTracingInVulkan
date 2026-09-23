#pragma once

#include <cstdint>

namespace Vulkan::RayTracing
{
	inline constexpr std::uint32_t CohortProbeTraceFirstShaderType = 26;
	inline constexpr std::uint32_t CohortProbeWorkFirstShaderType = 27;
	inline constexpr std::uint32_t CohortProbeMultiTraceAFirstShaderType = 28;
	inline constexpr std::uint32_t CohortProbeMultiTraceBFirstShaderType = 29;
	inline constexpr std::uint32_t CohortProbeCleanSplitShaderType = 30;
	inline constexpr std::uint32_t CohortProbeCleanCommonShaderType = 31;
	inline constexpr std::uint32_t CohortProbeWidth = 32;
	inline constexpr bool IsImageProbeShaderType(const std::uint32_t shaderType)
	{
		return shaderType >= 32 && shaderType <= 34;
	}
	inline constexpr std::uint32_t CohortProbeRows = 4;

	inline constexpr bool IsCohortProbeShaderType(const std::uint32_t shaderType)
	{
		return shaderType == CohortProbeTraceFirstShaderType ||
			shaderType == CohortProbeWorkFirstShaderType ||
			shaderType == CohortProbeMultiTraceAFirstShaderType ||
			shaderType == CohortProbeMultiTraceBFirstShaderType ||
			shaderType == CohortProbeCleanSplitShaderType ||
			shaderType == CohortProbeCleanCommonShaderType;
	}

	// Default-off hooks for an explicitly requested Nsight Graphics capture.
	// They resolve the injected public SDK entry points dynamically so normal
	// builds and executions do not depend on an Nsight installation.
	bool BeginCohortProbeNsightCapture();
	void EndCohortProbeNsightCapture();
}
