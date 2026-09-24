#include "RayTracer.hpp"
#include "UserInterface.hpp"
#include "UserSettings.hpp"
#include "Assets/Model.hpp"
#include "Assets/Scene.hpp"
#include "Assets/Texture.hpp"
#include "Assets/UniformBuffer.hpp"
#include "Utilities/Exception.hpp"
#include "Utilities/Glm.hpp"
#include "Vulkan/Device.hpp"
#include "Vulkan/RayTracing/CohortProbe.hpp"
#include "Vulkan/SwapChain.hpp"
#include "Vulkan/Window.hpp"
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cctype>
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>

namespace
{
	const bool EnableValidationLayers =
#ifdef NDEBUG
		false;
#else
		true;
#endif

	std::string SanitizeSceneName(std::string name)
	{
		for (char& ch : name)
		{
			const auto uch = static_cast<unsigned char>(ch);
			if (std::isalnum(uch))
			{
				ch = static_cast<char>(std::tolower(uch));
			}
			else
			{
				ch = '_';
			}
		}

		std::string sanitized;
		sanitized.reserve(name.size());
		bool previousUnderscore = false;
		for (char ch : name)
		{
			if (ch == '_')
			{
				if (!previousUnderscore)
				{
					sanitized.push_back(ch);
				}
				previousUnderscore = true;
			}
			else
			{
				sanitized.push_back(ch);
				previousUnderscore = false;
			}
		}

		while (!sanitized.empty() && sanitized.front() == '_')
		{
			sanitized.erase(sanitized.begin());
		}

		while (!sanitized.empty() && sanitized.back() == '_')
		{
			sanitized.pop_back();
		}

		return sanitized.empty() ? "scene" : sanitized;
	}

	std::string BuildOutputFilename(const uint32_t sceneIndex)
	{
		const auto now = std::chrono::system_clock::now();
		const auto time = std::chrono::system_clock::to_time_t(now);
		std::tm localTime{};
		localtime_r(&time, &localTime);

		std::ostringstream filename;
		filename << std::put_time(&localTime, "%Y%m%d-%H%M%S");
		filename << "_" << SanitizeSceneName(SceneList::AllScenes.at(sceneIndex).first);
		filename << ".png";
		return filename.str();
	}
}

RayTracer::RayTracer(const UserSettings& userSettings, const Vulkan::WindowConfig& windowConfig, const VkPresentModeKHR presentMode) :
	Application(windowConfig, presentMode, EnableValidationLayers),
	userSettings_(userSettings)
{
	CheckFramebufferSize();
}

RayTracer::~RayTracer()
{
	scene_.reset();
}

Assets::UniformBufferObject RayTracer::GetUniformBufferObject(const VkExtent2D extent) const
{
	const auto& init = cameraInitialSate_;

	Assets::UniformBufferObject ubo = {};
	ubo.ModelView = modelViewController_.ModelView();
	ubo.Projection = glm::perspective(glm::radians(userSettings_.FieldOfView), extent.width / static_cast<float>(extent.height), 0.1f, 10000.0f);
	ubo.Projection[1][1] *= -1; // Inverting Y for Vulkan, https://matthewwellings.com/blog/the-new-vulkan-coordinate-system/
	ubo.ModelViewInverse = glm::inverse(ubo.ModelView);
	ubo.ProjectionInverse = glm::inverse(ubo.Projection);
	// Native probe only: move the fixed centre ray without changing shader CFG.
	if (const char* direction = std::getenv("RT_COHORT_RAY_NDC"))
	{
		if (!Vulkan::RayTracing::IsCohortProbeShaderType(userSettings_.ShaderType) &&
			!Vulkan::RayTracing::IsImageProbeShaderType(userSettings_.ShaderType))
			throw std::invalid_argument("RT_COHORT_RAY_NDC requires a cohort/image probe");
		std::istringstream input(direction);
		float x = 0, y = 0;
		char comma = 0;
		if (!(input >> x >> comma >> y) || comma != ',' ||
			!std::isfinite(x) || !std::isfinite(y) || std::abs(x) > 1 || std::abs(y) > 1)
			throw std::invalid_argument("RT_COHORT_RAY_NDC must be finite x,y in [-1,1]");
		input >> std::ws;
		if (!input.eof()) throw std::invalid_argument("RT_COHORT_RAY_NDC has trailing text");
		ubo.ProjectionInverse[3] += x * ubo.ProjectionInverse[0] + y * ubo.ProjectionInverse[1];
	}
	ubo.LightPosition = init.LightPosition;
	ubo.LightRadius = init.LightRadius;
	ubo.Aperture = userSettings_.Aperture;
	ubo.FocusDistance = userSettings_.FocusDistance;
	ubo.TotalNumberOfSamples = totalNumberOfSamples_;
	ubo.NumberOfSamples = numberOfSamples_;
	ubo.NumberOfBounces = userSettings_.NumberOfBounces;
	ubo.NumberOfShadows = userSettings_.NumberOfShadows;
	ubo.Width = userSettings_.Width;
	ubo.Height = userSettings_.Height;
	// RANDOM SEED
	ubo.RandomSeed = 1;
	ubo.HasSky = init.HasSky;
	ubo.ShowHeatmap = userSettings_.ShowHeatmap;
	ubo.HeatmapScale = userSettings_.HeatmapScale;

	return ubo;
}

void RayTracer::SetPhysicalDevice(
	VkPhysicalDevice physicalDevice, 
	std::vector<const char*>& requiredExtensions,
	VkPhysicalDeviceFeatures& deviceFeatures, 
	void* nextDeviceFeatures)
{
	// Required extensions.
	requiredExtensions.insert(requiredExtensions.end(),
		{
			// VK_KHR_SHADER_CLOCK is required for heatmap
			VK_KHR_SHADER_CLOCK_EXTENSION_NAME
		});
	if (Vulkan::RayTracing::IsCohortProbeShaderType(userSettings_.ShaderType) ||
		Vulkan::RayTracing::IsImageProbeShaderType(userSettings_.ShaderType))
	{
		requiredExtensions.push_back(VK_NV_SHADER_SM_BUILTINS_EXTENSION_NAME);
	}
	
	// Opt-in into mandatory device features.
	VkPhysicalDeviceShaderClockFeaturesKHR shaderClockFeatures = {};
	shaderClockFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR;
	shaderClockFeatures.pNext = nextDeviceFeatures;
	shaderClockFeatures.shaderSubgroupClock = true;
	shaderClockFeatures.shaderDeviceClock =
		Vulkan::RayTracing::IsCohortProbeShaderType(userSettings_.ShaderType) ||
		Vulkan::RayTracing::IsImageProbeShaderType(userSettings_.ShaderType);
	
	deviceFeatures.fillModeNonSolid = true;
	deviceFeatures.samplerAnisotropy = true;
	deviceFeatures.shaderInt64 = true;

	Application::SetPhysicalDevice(physicalDevice, requiredExtensions, deviceFeatures, &shaderClockFeatures);
}

void RayTracer::OnDeviceSet()
{
	Application::OnDeviceSet();

	LoadScene(userSettings_.SceneIndex);
	if (userSettings_.IsRayTraced)
	{
		CreateAccelerationStructures();
	}
}

void RayTracer::CreateSwapChain()
{
	Application::CreateSwapChain();

	#ifndef OFFSCREEN_RENDERING
	userInterface_.reset(new UserInterface(CommandPool(), SwapChain(), DepthBuffer(), userSettings_));
	#endif

	resetAccumulation_ = true;

	CheckFramebufferSize();
}

void RayTracer::DeleteSwapChain()
{
	userInterface_.reset();

	Application::DeleteSwapChain();
}

void RayTracer::DrawFrame()
{
	// Check if the scene has been changed by the user.
	if (sceneIndex_ != static_cast<uint32_t>(userSettings_.SceneIndex))
	{
		Device().WaitIdle();
		DeleteSwapChain();
		if (userSettings_.IsRayTraced)
		{
			DeleteAccelerationStructures();
		}
		LoadScene(userSettings_.SceneIndex);
		if (userSettings_.IsRayTraced)
		{
			CreateAccelerationStructures();
		}
		CreateSwapChain();
		return;
	}

	// Check if the accumulation buffer needs to be reset.
	if (resetAccumulation_ || 
		userSettings_.RequiresAccumulationReset(previousSettings_) || 
		!userSettings_.AccumulateRays)
	{
		totalNumberOfSamples_ = 0;
		resetAccumulation_ = false;
	}

	previousSettings_ = userSettings_;

	// Keep track of our sample count.
	numberOfSamples_ = glm::clamp(userSettings_.MaxNumberOfSamples - totalNumberOfSamples_, 0u, userSettings_.NumberOfSamples);
	totalNumberOfSamples_ += numberOfSamples_;
	const bool sampleBudgetReached = totalNumberOfSamples_ >= userSettings_.MaxNumberOfSamples;

	const bool nsightCapture =
		(Vulkan::RayTracing::IsCohortProbeShaderType(userSettings_.ShaderType) ||
		 Vulkan::RayTracing::IsImageProbeShaderType(userSettings_.ShaderType)) &&
		Vulkan::RayTracing::BeginCohortProbeNsightCapture();
	try
	{
		Application::DrawFrame();
	}
	catch (...)
	{
		if (nsightCapture)
		{
			// Preserve the rendering exception if capture cleanup also fails.
			try
			{
				Vulkan::RayTracing::EndCohortProbeNsightCapture();
			}
			catch (...)
			{
			}
		}
		throw;
	}
	if (nsightCapture)
	{
		Device().WaitIdle();
		Vulkan::RayTracing::EndCohortProbeNsightCapture();
	}

	#ifdef OFFSCREEN_RENDERING
	if (sampleBudgetReached)
	{
		if (IsSimulatorRun())
		{
			// In simulator mode, Vulkan-Sim already writes the final SCENE.ppm.
			// Waiting for the last submitted fence is enough to ensure that frame finished
			// without taking the more fragile full-device idle + readback path.
			WaitForLastSubmittedFrame(std::numeric_limits<uint64_t>::max());
		}
		else
		{
			Device().WaitIdle();
			SaveCohortTiming();
			if (Vulkan::RayTracing::IsImageProbeShaderType(userSettings_.ShaderType) || userSettings_.ShaderType == 35)
			{
				SaveImageProbe();
			}
			else if (Vulkan::RayTracing::IsCohortProbeShaderType(userSettings_.ShaderType))
			{
				const char* output = std::getenv("RT_COHORT_PROBE_OUTPUT");
				SaveCohortProbeCsv(output != nullptr && output[0] != '\0'
					? output : "cohort_probe.csv");
			}
			else
			{
				SaveOutputPng(std::filesystem::absolute(BuildOutputFilename(sceneIndex_)).string());
			}
		}
		Window().Close();
	}
	#endif
}

void RayTracer::Render(VkCommandBuffer commandBuffer, const uint32_t imageIndex)
{
	// Record delta time between calls to Render.
	const auto prevTime = time_;
	time_ = Window().GetTime();
	const auto timeDelta = time_ - prevTime;

	// Update the camera position / angle.
	resetAccumulation_ = modelViewController_.UpdateCamera(cameraInitialSate_.ControlSpeed, timeDelta);

	// Check the current state of the benchmark, update it for the new frame.
	CheckAndUpdateBenchmarkState(prevTime);

	// Render the scene
	userSettings_.IsRayTraced
		? Vulkan::RayTracing::Application::Render(commandBuffer, imageIndex)
		: Vulkan::Application::Render(commandBuffer, imageIndex);

	// Render the UI
	Statistics stats = {};
	stats.FramebufferSize = Window().FramebufferSize();
	stats.FrameRate = static_cast<float>(1 / timeDelta);

	if (userSettings_.IsRayTraced)
	{
		const auto extent = SwapChain().Extent();

		stats.RayRate = static_cast<float>(
			double(extent.width*extent.height)*numberOfSamples_
			/ (timeDelta * 1000000000));

		stats.TotalSamples = totalNumberOfSamples_;
	}

	#ifndef OFFSCREEN_RENDERING
	userInterface_->Render(commandBuffer, SwapChainFrameBuffer(imageIndex), stats);
	#endif
}

void RayTracer::OnKey(int key, int scancode, int action, int mods)
{
	if (userInterface_->WantsToCaptureKeyboard())
	{
		return;
	}

	if (action == GLFW_PRESS)
	{		
		switch (key)
		{
		case GLFW_KEY_ESCAPE: Window().Close(); break;
		default: break;
		}

		// Settings (toggle switches)
		if (!userSettings_.Benchmark)
		{
			switch (key)
			{
			case GLFW_KEY_F1: userSettings_.ShowSettings = !userSettings_.ShowSettings; break;
			case GLFW_KEY_F2: userSettings_.ShowOverlay = !userSettings_.ShowOverlay; break;
			case GLFW_KEY_R: userSettings_.IsRayTraced = !userSettings_.IsRayTraced; break;
			case GLFW_KEY_H: userSettings_.ShowHeatmap = !userSettings_.ShowHeatmap; break;
			case GLFW_KEY_P: isWireFrame_ = !isWireFrame_; break;
			default: break;
			}
		}
	}

	// Camera motions
	if (!userSettings_.Benchmark)
	{
		resetAccumulation_ |= modelViewController_.OnKey(key, scancode, action, mods);
	}
}

void RayTracer::OnCursorPosition(const double xpos, const double ypos)
{
	if (!HasSwapChain() ||
		userSettings_.Benchmark ||
		userInterface_->WantsToCaptureKeyboard() || 
		userInterface_->WantsToCaptureMouse())
	{
		return;
	}

	// Camera motions
	resetAccumulation_ |= modelViewController_.OnCursorPosition(xpos, ypos);
}

void RayTracer::OnMouseButton(const int button, const int action, const int mods)
{
	if (!HasSwapChain() || 
		userSettings_.Benchmark ||
		userInterface_->WantsToCaptureMouse())
	{
		return;
	}

	// Camera motions
	resetAccumulation_ |= modelViewController_.OnMouseButton(button, action, mods);
}

void RayTracer::OnScroll(const double xoffset, const double yoffset)
{
	if (!HasSwapChain() ||
		userSettings_.Benchmark ||
		userInterface_->WantsToCaptureMouse())
	{
		return;
	}

	const auto prevFov = userSettings_.FieldOfView;
	userSettings_.FieldOfView = std::clamp(
		static_cast<float>(prevFov - yoffset),
		UserSettings::FieldOfViewMinValue,
		UserSettings::FieldOfViewMaxValue);

	resetAccumulation_ = prevFov != userSettings_.FieldOfView;
}

void RayTracer::LoadScene(const uint32_t sceneIndex)
{
	auto [models, textures] = SceneList::AllScenes[sceneIndex].second(cameraInitialSate_);

	// If there are no texture, add a dummy one. It makes the pipeline setup a lot easier.
	if (textures.empty())
	{
		textures.push_back(Assets::Texture::LoadTexture("../assets/textures/white.png", Vulkan::SamplerConfig()));
	}
	
	scene_.reset(new Assets::Scene(CommandPool(), std::move(models), std::move(textures)));
	sceneIndex_ = sceneIndex;

	userSettings_.FieldOfView = cameraInitialSate_.FieldOfView;
	userSettings_.Aperture = cameraInitialSate_.Aperture;
	userSettings_.FocusDistance = cameraInitialSate_.FocusDistance;

	modelViewController_.Reset(cameraInitialSate_.ModelView);

	periodTotalFrames_ = 0;
	resetAccumulation_ = true;
}

void RayTracer::CheckAndUpdateBenchmarkState(double prevTime)
{
	if (!userSettings_.Benchmark)
	{
		return;
	}
	
	// Initialise scene benchmark timers
	if (periodTotalFrames_ == 0)
	{
		std::cout << std::endl;
		std::cout << "Benchmark: Start scene #" << sceneIndex_ << " '" << SceneList::AllScenes[sceneIndex_].first << "'" << std::endl;
		sceneInitialTime_ = time_;
		periodInitialTime_ = time_;
	}

	// Print out the frame rate at regular intervals.
	{
		const double period = 5;
		const double prevTotalTime = prevTime - periodInitialTime_;
		const double totalTime = time_ - periodInitialTime_;

		if (periodTotalFrames_ != 0 && static_cast<uint64_t>(prevTotalTime / period) != static_cast<uint64_t>(totalTime / period))
		{
			std::cout << "Benchmark: " << periodTotalFrames_ / totalTime << " fps" << std::endl;
			periodInitialTime_ = time_;
			periodTotalFrames_ = 0;
		}

		periodTotalFrames_++;
	}

	// If in benchmark mode, bail out from the scene if we've reached the time or sample limit.
	{
		const bool timeLimitReached = periodTotalFrames_ != 0 && Window().GetTime() - sceneInitialTime_ > userSettings_.BenchmarkMaxTime;
		const bool sampleLimitReached = numberOfSamples_ == 0;

		if (timeLimitReached || sampleLimitReached)
		{
			if (!userSettings_.BenchmarkNextScenes || static_cast<size_t>(userSettings_.SceneIndex) == SceneList::AllScenes.size() - 1)
			{
				Window().Close();
				return;
			}

			std::cout << std::endl;
			userSettings_.SceneIndex += 1;
		}
	}
}

void RayTracer::CheckFramebufferSize() const
{
	// Check the framebuffer size when requesting a fullscreen window, as it's not guaranteed to match.
	const auto& cfg = Window().Config();
	const auto fbSize = Window().FramebufferSize();
	
	if (userSettings_.Benchmark && cfg.Fullscreen && (fbSize.width != cfg.Width || fbSize.height != cfg.Height))
	{
		std::ostringstream out;
		out << "framebuffer fullscreen size mismatch (requested: ";
		out << cfg.Width << "x" << cfg.Height;
		out << ", got: ";
		out << fbSize.width << "x" << fbSize.height << ")";
		
		Throw(std::runtime_error(out.str()));
	}
}
