#include "CohortProbe.hpp"

#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <iostream>
#include <stdexcept>
#include <string>

namespace Vulkan::RayTracing
{
namespace
{
	struct NsightCaptureParameters
	{
		std::uint32_t version;
	};

	using NsightCaptureFunction = int (*)(NsightCaptureParameters*);

	constexpr std::uint32_t NsightCaptureParametersVersion =
		static_cast<std::uint32_t>(sizeof(NsightCaptureParameters)) | (1u << 16u);

	NsightCaptureFunction Resolve(const char* symbol)
	{
		static void* captureLibrary =
			dlopen("libngfx-capture-interception.so", RTLD_NOW | RTLD_NOLOAD);
		if (captureLibrary == nullptr)
		{
			return nullptr;
		}
		return reinterpret_cast<NsightCaptureFunction>(dlsym(captureLibrary, symbol));
	}

	void RequireSuccess(const char* operation, NsightCaptureFunction function)
	{
		if (function == nullptr)
		{
			throw std::runtime_error(std::string("Nsight Graphics capture symbol is unavailable: ") + operation);
		}

		NsightCaptureParameters parameters{NsightCaptureParametersVersion};
		const int result = function(&parameters);
		if (result != 0)
		{
			throw std::runtime_error(std::string("Nsight Graphics capture operation failed: ") +
				operation + " result=" + std::to_string(result));
		}
	}
}

bool BeginCohortProbeNsightCapture()
{
	const char* requested = std::getenv("RT_COHORT_NGFX_CAPTURE");
	if (requested == nullptr || std::strcmp(requested, "1") != 0)
	{
		return false;
	}

	static bool attempted = false;
	if (attempted)
	{
		return false;
	}
	attempted = true;

	RequireSuccess("InitializeCaptureActivityVulkan",
		Resolve("NGFX_GraphicsCapture_InitializeCaptureActivityVulkan"));
	RequireSuccess("StartCaptureVulkan",
		Resolve("NGFX_GraphicsCapture_StartCaptureVulkan"));
	std::cout << "RTV: Nsight Graphics cohort capture started" << std::endl;
	return true;
}

void EndCohortProbeNsightCapture()
{
	RequireSuccess("StopCaptureVulkan",
		Resolve("NGFX_GraphicsCapture_StopCaptureVulkan"));
	std::cout << "RTV: Nsight Graphics cohort capture stopped" << std::endl;
}
}
