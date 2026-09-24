#include "Application.hpp"
#include "CohortProbe.hpp"
#include "BottomLevelAccelerationStructure.hpp"
#include "DeviceProcedures.hpp"
#include "RayTracingPipeline.hpp"
#include "ShaderBindingTable.hpp"
#include "TopLevelAccelerationStructure.hpp"
#include "Assets/Model.hpp"
#include "Assets/Scene.hpp"
#include "Utilities/Exception.hpp"
#include "Utilities/Glm.hpp"
#include "Utilities/PngWriter.hpp"
#include "Vulkan/Buffer.hpp"
#include "Vulkan/Device.hpp"
#include "Vulkan/BufferUtil.hpp"
#include "Vulkan/Image.hpp"
#include "Vulkan/ImageMemoryBarrier.hpp"
#include "Vulkan/ImageView.hpp"
#include "Vulkan/PipelineLayout.hpp"
#include "Vulkan/SingleTimeCommands.hpp"
#include "Vulkan/SwapChain.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <numeric>
#include <vector>


namespace Vulkan::RayTracing {

namespace
{
	constexpr uint32_t MaxTextureSamplers = 256;

	template <class TAccelerationStructure>
	VkAccelerationStructureBuildSizesInfoKHR GetTotalRequirements(const std::vector<TAccelerationStructure>& accelerationStructures)
	{
		VkAccelerationStructureBuildSizesInfoKHR total{};
		printf("RTV: Total accel structure size = ");

		for (const auto& accelerationStructure : accelerationStructures)
		{
			total.accelerationStructureSize += accelerationStructure.BuildSizes().accelerationStructureSize;
			total.buildScratchSize += accelerationStructure.BuildSizes().buildScratchSize;
			total.updateScratchSize += accelerationStructure.BuildSizes().updateScratchSize;
			printf("0x%lx + ", accelerationStructure.BuildSizes().accelerationStructureSize);
		}

		printf("... = 0x%lx\n", total.accelerationStructureSize);
		return total;
	}

	std::uint8_t FloatToByte(float value)
	{
		if (!std::isfinite(value))
		{
			value = 0.0f;
		}

		value = std::clamp(value, 0.0f, 1.0f);
		return static_cast<std::uint8_t>(value * 255.0f + 0.5f);
	}
}

Application::Application(const WindowConfig& windowConfig, const VkPresentModeKHR presentMode, const bool enableValidationLayers) :
	Vulkan::Application(windowConfig, presentMode, enableValidationLayers)
{
}

Application::~Application()
{
	if (cohortTimingPool_ != VK_NULL_HANDLE)
		vkDestroyQueryPool(Device().Handle(), cohortTimingPool_, nullptr);
	if (const char* manifest = std::getenv("VULKAN_SIM_WORKLOAD_MANIFEST");
		manifest != nullptr && manifest[0] != '\0')
	{
		void* simulatorLibrary = dlopen("libcudart.so", RTLD_NOW | RTLD_NOLOAD);
		using Finalize = bool (*)();
		Finalize finalize = simulatorLibrary == nullptr ? nullptr :
			reinterpret_cast<Finalize>(dlsym(simulatorLibrary,
				"gpgpusim_mixed_workload_finalize"));
		if (finalize == nullptr || !finalize())
		{
			std::fprintf(stderr, "GPGPU-Sim MIXED_KERNEL_TASK_FAULT "
				"fault=workload_finalization_failed\n");
			std::abort();
		}
		dlclose(simulatorLibrary);
	}
	Application::DeleteSwapChain();
	DeleteAccelerationStructures();

	rayTracingProperties_.reset();
	deviceProcedures_.reset();
}

void Application::SetPhysicalDevice(
	VkPhysicalDevice physicalDevice,
	std::vector<const char*>& requiredExtensions,
	VkPhysicalDeviceFeatures& deviceFeatures,
	void* nextDeviceFeatures)
{
	// Required extensions.
	requiredExtensions.insert(requiredExtensions.end(),
	{	
		VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
		VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
		VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME,
		//"VK_KHR_shader_non_semantic_info"
	});

	// Required device features.
	VkPhysicalDeviceBufferDeviceAddressFeatures bufferDeviceAddressFeatures = {};
	bufferDeviceAddressFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
	bufferDeviceAddressFeatures.pNext = nextDeviceFeatures;
	bufferDeviceAddressFeatures.bufferDeviceAddress = true;

	VkPhysicalDeviceAccelerationStructureFeaturesKHR accelerationStructureFeatures = {};
	accelerationStructureFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
	accelerationStructureFeatures.pNext = &bufferDeviceAddressFeatures;
	accelerationStructureFeatures.accelerationStructure = true;
	
	VkPhysicalDeviceRayTracingPipelineFeaturesKHR rayTracingFeatures = {};
	rayTracingFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR;
	rayTracingFeatures.pNext = &accelerationStructureFeatures;
	rayTracingFeatures.rayTracingPipeline = true;

	Vulkan::Application::SetPhysicalDevice(physicalDevice, requiredExtensions, deviceFeatures, &rayTracingFeatures);
}

void Application::OnDeviceSet()
{
	Vulkan::Application::OnDeviceSet();

	deviceProcedures_.reset(new DeviceProcedures(Device()));
	rayTracingProperties_.reset(new RayTracingProperties(Device()));
}

void Application::CreateAccelerationStructures()
{
	const auto timer = std::chrono::high_resolution_clock::now();

	SingleTimeCommands::Submit(CommandPool(), [this](VkCommandBuffer commandBuffer)
	{
		CreateBottomLevelStructures(commandBuffer);
		CreateTopLevelStructures(commandBuffer);
	});

	topScratchBuffer_.reset();
	topScratchBufferMemory_.reset();
	bottomScratchBuffer_.reset();
	bottomScratchBufferMemory_.reset();

	const auto elapsed = std::chrono::duration<float, std::chrono::seconds::period>(std::chrono::high_resolution_clock::now() - timer).count();
	std::cout << "- built acceleration structures in " << elapsed << "s" << std::endl;
}

void Application::DeleteAccelerationStructures()
{
	topAs_.clear();
	instancesBuffer_.reset();
	instancesBufferMemory_.reset();
	topScratchBuffer_.reset();
	topScratchBufferMemory_.reset();
	topBuffer_.reset();
	topBufferMemory_.reset();

	bottomAs_.clear();
	bottomScratchBuffer_.reset();
	bottomScratchBufferMemory_.reset();
	bottomBuffer_.reset();
	bottomBufferMemory_.reset();
}

void Application::CreateSwapChain()
{
	Vulkan::Application::CreateSwapChain();

	if (!UseRayTracingPipeline())
	{
		return;
	}

	CreateOutputImage();

	rayTracingPipeline_.reset(new RayTracingPipeline(*deviceProcedures_, SwapChain(), topAs_[0], *accumulationImageView_, *outputImageView_, UniformBuffers(), GetScene(), GetShaderType()));

	const std::vector<ShaderBindingTable::Entry> rayGenPrograms = { {rayTracingPipeline_->RayGenShaderIndex(), {}} };
	const std::vector<ShaderBindingTable::Entry> missPrograms = { {rayTracingPipeline_->MissShaderIndex(), {}} };
#ifdef USE_PROCEDURALS
	std::vector<ShaderBindingTable::Entry> hitGroups = { {rayTracingPipeline_->TriangleHitGroupIndex(), {}},{rayTracingPipeline_->ProceduralHitGroupIndex(), {}}, {rayTracingPipeline_->ProceduralCubeHitGroupIndex(), {}}, {rayTracingPipeline_->ProceduralCylinderHitGroupIndex(), {}}/*, {rayTracingPipeline_->ProceduralMandelbulbHitGroupIndex(), {}}*/ };
#else
	std::vector<ShaderBindingTable::Entry> hitGroups = { {rayTracingPipeline_->TriangleHitGroupIndex(), {}} };
#endif
	std::vector<ShaderBindingTable::Entry> callablePrograms;
	if (GetShaderType() == 35)
		hitGroups = {{rayTracingPipeline_->TriangleHitGroupIndex(), {}},
			{rayTracingPipeline_->SecondTriangleHitGroupIndex(), {}}};
	for (const uint32_t groupIndex : rayTracingPipeline_->CallableShaderIndexes())
	{
		callablePrograms.push_back({groupIndex, {}});
	}
	shaderBindingTable_.reset(new ShaderBindingTable(*deviceProcedures_, *rayTracingPipeline_, *rayTracingProperties_, rayGenPrograms, missPrograms, hitGroups, callablePrograms));
}

void Application::DeleteSwapChain()
{
	shaderBindingTable_.reset();
	rayTracingPipeline_.reset();
	outputImageView_.reset();
	outputImage_.reset();
	outputImageMemory_.reset();
	accumulationImageView_.reset();
	accumulationImage_.reset();
	accumulationImageMemory_.reset();

	Vulkan::Application::DeleteSwapChain();
}

void Application::Render(VkCommandBuffer commandBuffer, const uint32_t imageIndex)
{
	const auto extent = SwapChain().Extent();

	VkDescriptorSet descriptorSets[] = { rayTracingPipeline_->DescriptorSet(imageIndex) };

	VkImageSubresourceRange subresourceRange = {};
	subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	subresourceRange.baseMipLevel = 0;
	subresourceRange.levelCount = 1;
	subresourceRange.baseArrayLayer = 0;
	subresourceRange.layerCount = 1;

	// Acquire destination images for rendering.
	ImageMemoryBarrier::Insert(commandBuffer, accumulationImage_->Handle(), subresourceRange, 0,
		VK_ACCESS_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);

	ImageMemoryBarrier::Insert(commandBuffer, outputImage_->Handle(), subresourceRange, 0,
		VK_ACCESS_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);

	// Bind ray tracing pipeline.
	printf("RTV: Bind ray tracing pipeline...\n");
	vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, rayTracingPipeline_->Handle());
	printf("RTV: Bind descriptor sets...\n");
	vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, rayTracingPipeline_->PipelineLayout().Handle(), 0, 1, descriptorSets, 0, nullptr);

	// Describe the shader binding table.
	VkStridedDeviceAddressRegionKHR raygenShaderBindingTable = {};
	raygenShaderBindingTable.deviceAddress = shaderBindingTable_->RayGenDeviceAddress();
	raygenShaderBindingTable.stride = shaderBindingTable_->RayGenEntrySize();
	raygenShaderBindingTable.size = shaderBindingTable_->RayGenSize();

	VkStridedDeviceAddressRegionKHR missShaderBindingTable = {};
	missShaderBindingTable.deviceAddress = shaderBindingTable_->MissDeviceAddress();
	missShaderBindingTable.stride = shaderBindingTable_->MissEntrySize();
	missShaderBindingTable.size = shaderBindingTable_->MissSize();

	VkStridedDeviceAddressRegionKHR hitShaderBindingTable = {};
	hitShaderBindingTable.deviceAddress = shaderBindingTable_->HitGroupDeviceAddress();
	hitShaderBindingTable.stride = shaderBindingTable_->HitGroupEntrySize();
	hitShaderBindingTable.size = shaderBindingTable_->HitGroupSize();

	VkStridedDeviceAddressRegionKHR callableShaderBindingTable = {};
	callableShaderBindingTable.deviceAddress = shaderBindingTable_->CallableDeviceAddress();
	callableShaderBindingTable.stride = shaderBindingTable_->CallableEntrySize();
	callableShaderBindingTable.size = shaderBindingTable_->CallableSize();

	// Execute ray tracing shaders.
	const char* mixedManifest = std::getenv("VULKAN_SIM_WORKLOAD_MANIFEST");
	if (mixedManifest != nullptr && mixedManifest[0] != '\0')
	{
		// This is a bounded same-process feasibility probe, not a compute
		// launch.  The actual CUDA/PTX adapter will use this shared library.
		void* simulatorLibrary = dlopen("libcudart.so", RTLD_NOW | RTLD_NOLOAD);
		using IdentityProbe = bool (*)(void**, void**, void**);
		IdentityProbe probe = simulatorLibrary == nullptr ? nullptr :
			reinterpret_cast<IdentityProbe>(dlsym(simulatorLibrary,
				"gpgpusim_mixed_workload_identity"));
		void* context = nullptr;
		void* gpu = nullptr;
		void* manager = nullptr;
		if (probe == nullptr || !probe(&context, &gpu, &manager))
		{
			std::fprintf(stderr, "GPGPU-Sim MIXED_KERNEL_INSTANCE_FAULT "
				"fault=host_simulator_bridge_unavailable\n");
			std::abort();
		}
		std::printf("GPGPU-Sim MIXED_KERNEL_INSTANCE origin=host "
			"context=%p gpu=%p manager=%p\n", context, gpu, manager);
		using Prepare = bool (*)(const char*);
		Prepare prepare = reinterpret_cast<Prepare>(dlsym(simulatorLibrary,
			"gpgpusim_mixed_compute_prepare"));
		if (prepare == nullptr || !prepare(mixedManifest))
		{
			std::fprintf(stderr, "GPGPU-Sim MIXED_KERNEL_TASK_FAULT "
				"fault=compute_frontend_prepare_failed\n");
			std::abort();
		}
		dlclose(simulatorLibrary);
	}
	printf("RTV: Trace ray...\n");
	const uint32_t traceHeight = IsCohortProbeShaderType(GetShaderType()) ? 1u : extent.height;
	const char* timingPath = std::getenv("RT_COHORT_TIMING_OUTPUT");
	const bool timed = timingPath != nullptr && timingPath[0] != '\0' &&
		(IsCohortProbeShaderType(GetShaderType()) || IsImageProbeShaderType(GetShaderType()));
	if (timed)
	{
		if (const char* batch = std::getenv("RT_COHORT_TIMING_BATCH"))
		{
			const std::string value(batch);
			if (value != "1" && value != "16")
				Throw(std::invalid_argument("RT_COHORT_TIMING_BATCH must be 1 or 16"));
			cohortTimingBatch_ = value == "16" ? 16u : 1u;
		}
		if (cohortTimingPool_ != VK_NULL_HANDLE)
			Throw(std::runtime_error("cohort timing requires a single frame"));
		VkPhysicalDeviceProperties properties{};
		vkGetPhysicalDeviceProperties(Device().PhysicalDevice(), &properties);
		cohortTimestampPeriod_ = properties.limits.timestampPeriod;
		uint32_t count = 0;
		vkGetPhysicalDeviceQueueFamilyProperties(Device().PhysicalDevice(), &count, nullptr);
		std::vector<VkQueueFamilyProperties> families(count);
		vkGetPhysicalDeviceQueueFamilyProperties(Device().PhysicalDevice(), &count, families.data());
		cohortTimestampBits_ = families.at(Device().GraphicsFamilyIndex()).timestampValidBits;
		if (cohortTimestampBits_ == 0 || cohortTimestampPeriod_ <= 0)
			Throw(std::runtime_error("graphics queue has no timestamp support"));
		VkQueryPoolCreateInfo info{};
		info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
		info.queryType = VK_QUERY_TYPE_TIMESTAMP;
		info.queryCount = CohortTimingSamples * 2;
		if (vkCreateQueryPool(Device().Handle(), &info, nullptr, &cohortTimingPool_) != VK_SUCCESS)
			Throw(std::runtime_error("cannot create cohort timestamp query pool"));
		vkCmdResetQueryPool(commandBuffer, cohortTimingPool_, 0, info.queryCount);
	}
	uint32_t warmups = timed ? 64u : 0u;
	if (timed)
	{
		if (const char* requested = std::getenv("RT_COHORT_WARMUPS"))
		{
			std::string value(requested);
			if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos || value.size() > 5)
				Throw(std::invalid_argument("RT_COHORT_WARMUPS must be 0..32768"));
			const auto count = std::stoul(value);
			if (count > 32768) Throw(std::invalid_argument("RT_COHORT_WARMUPS must be 0..32768"));
			warmups = static_cast<uint32_t>(count);
		}
	}
	const uint32_t dispatches = timed ? warmups + CohortTimingSamples * cohortTimingBatch_ : 1u;
	for (uint32_t i = 0; i < dispatches; ++i)
	{
		if (i != 0)
		{
			VkMemoryBarrier barrier{};
			barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
			barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
			barrier.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
			vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
				VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
		}
		if (timed && i >= warmups && (i - warmups) % cohortTimingBatch_ == 0)
		{
			// Drain preceding work before the start timestamp, and prevent the
			// next dispatch from running ahead of that timestamp. The measured
			// interval includes this identical execution-barrier cost in all modes.
			vkCmdWriteTimestamp(commandBuffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
				cohortTimingPool_, ((i - warmups) / cohortTimingBatch_) * 2);
			vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
				VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 0, nullptr);
		}
		deviceProcedures_->vkCmdTraceRaysKHR(commandBuffer,
			&raygenShaderBindingTable, &missShaderBindingTable, &hitShaderBindingTable, &callableShaderBindingTable,
			extent.width, traceHeight, 1);
		if (timed && i >= warmups && (i - warmups + 1) % cohortTimingBatch_ == 0)
			vkCmdWriteTimestamp(commandBuffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
				cohortTimingPool_, ((i - warmups) / cohortTimingBatch_) * 2 + 1);
	}
	printf("RTV: (%d x %d x 1) SBT raygen %p, miss %p, hit %p, callable %p\n", extent.width, traceHeight, &raygenShaderBindingTable, &missShaderBindingTable, &hitShaderBindingTable, &callableShaderBindingTable);

	// Acquire output image and swap-chain image for copying.
	ImageMemoryBarrier::Insert(commandBuffer, outputImage_->Handle(), subresourceRange, 
		VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);

	ImageMemoryBarrier::Insert(commandBuffer, SwapChain().Images()[imageIndex], subresourceRange, 0,
		VK_ACCESS_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

	// Copy output image into swap-chain image.
	VkImageCopy copyRegion;
	copyRegion.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
	copyRegion.srcOffset = { 0, 0, 0 };
	copyRegion.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
	copyRegion.dstOffset = { 0, 0, 0 };
	copyRegion.extent = { extent.width, extent.height, 1 };

	printf("RTV: Copy image...\n");
	vkCmdCopyImage(commandBuffer,
		outputImage_->Handle(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		SwapChain().Images()[imageIndex], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		1, &copyRegion);

	ImageMemoryBarrier::Insert(commandBuffer, SwapChain().Images()[imageIndex], subresourceRange, VK_ACCESS_TRANSFER_WRITE_BIT,
		0, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
	if (timed)
		std::cout << "COHORT_GPU_WINDOW_BEGIN_US " << std::chrono::duration_cast<std::chrono::microseconds>(
			std::chrono::system_clock::now().time_since_epoch()).count()
			<< " warmups=" << warmups << std::endl;
}

void Application::CreateBottomLevelStructures(VkCommandBuffer commandBuffer)
{
	const auto& scene = GetScene();
	const auto& debugUtils = Device().DebugUtils();
	
	// Bottom level acceleration structure
	// Triangles via vertex buffers. Procedurals via AABBs.
	uint32_t vertexOffset = 0;
	uint32_t indexOffset = 0;
	uint32_t aabbOffset = 0;

	for (const auto& model : scene.Models())
	{
		const auto vertexCount = static_cast<uint32_t>(model.NumberOfVertices());
		const auto indexCount = static_cast<uint32_t>(model.NumberOfIndices());
		BottomLevelGeometry geometries;
		
		if (model.Procedural())
			geometries.AddGeometryAabb(scene, aabbOffset, 1, true);
		else if (model.ProceduralCube())
			geometries.AddGeometryCubeAabb(scene, aabbOffset, 1, true);
		else if (model.ProceduralCylinder())
			geometries.AddGeometryCylinderAabb(scene, aabbOffset, 1, true);
		else if (model.ProceduralMandelbulb()) {
			printf("MANDELBULB OOF!\n");
			assert(false);
			geometries.AddGeometryMandelbulbAabb(scene, aabbOffset, 1, true);
		}
		else
			geometries.AddGeometryTriangles(scene, vertexOffset, vertexCount, indexOffset, indexCount, true);

		/*model.Procedural()
			? geometries.AddGeometryAabb(scene, aabbOffset, 1, true)
			: geometries.AddGeometryTriangles(scene, vertexOffset, vertexCount, indexOffset, indexCount, true);*/

		bottomAs_.emplace_back(*deviceProcedures_, *rayTracingProperties_, geometries);

		vertexOffset += vertexCount * sizeof(Assets::Vertex);
		indexOffset += indexCount * sizeof(uint32_t);
		aabbOffset += sizeof(VkAabbPositionsKHR);
	}

	// Allocate the structures memory.
	const auto total = GetTotalRequirements(bottomAs_);

	bottomBuffer_.reset(new Buffer(Device(), total.accelerationStructureSize, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR));
	bottomBufferMemory_.reset(new DeviceMemory(bottomBuffer_->AllocateMemory(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)));
	bottomScratchBuffer_.reset(new Buffer(Device(), total.buildScratchSize, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT));
	bottomScratchBufferMemory_.reset(new DeviceMemory(bottomScratchBuffer_->AllocateMemory(VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)));

	printf("RTV: Created buffer for 0x%lx size BLAS at %p\n", total.accelerationStructureSize, bottomBuffer_->Handle());
	debugUtils.SetObjectName(bottomBuffer_->Handle(), "BLAS Buffer");
	debugUtils.SetObjectName(bottomBufferMemory_->Handle(), "BLAS Memory");
	debugUtils.SetObjectName(bottomScratchBuffer_->Handle(), "BLAS Scratch Buffer");
	debugUtils.SetObjectName(bottomScratchBufferMemory_->Handle(), "BLAS Scratch Memory");

	// Generate the structures.
	VkDeviceSize resultOffset = 0;
	VkDeviceSize scratchOffset = 0;

	for (size_t i = 0; i != bottomAs_.size(); ++i)
	{
		printf("RTV: Creating bottom level acceleration structure %ld...\n", i);
		bottomAs_[i].Generate(commandBuffer, *bottomScratchBuffer_, scratchOffset, *bottomBuffer_, resultOffset);
		
		resultOffset += bottomAs_[i].BuildSizes().accelerationStructureSize;
		scratchOffset += bottomAs_[i].BuildSizes().buildScratchSize;

		debugUtils.SetObjectName(bottomAs_[i].Handle(), ("BLAS #" + std::to_string(i)).c_str());
	}
}

void Application::CreateTopLevelStructures(VkCommandBuffer commandBuffer)
{
	const auto& scene = GetScene();
	const auto& debugUtils = Device().DebugUtils();

	// Top level acceleration structure
	std::vector<VkAccelerationStructureInstanceKHR> instances;

	// Hit group 0: triangles
	// Hit group 1: procedurals
	// Hit group 2: proceduralCubes
	// Hit group 3: proceduralCylinder
	// Hit group 4: proceduralMandelbulb

	uint32_t instanceId = 0;

	printf("RTV: Adding %ld BLAS instances\n", scene.Models().size());
	for (const auto& model : scene.Models())
	{
		int hitGroupID;
		if (GetShaderType() == 35)
			hitGroupID = static_cast<int>(instanceId);
		else if (model.Procedural())
			hitGroupID = 1;
		else if (model.ProceduralCube())
			hitGroupID = 2;
		else if (model.ProceduralCylinder())
			hitGroupID = 3;
		else if (model.ProceduralMandelbulb())
			hitGroupID = 4;
		else
			hitGroupID = 0;

		instances.push_back(TopLevelAccelerationStructure::CreateInstance(
			bottomAs_[instanceId], glm::mat4(1), instanceId, hitGroupID));

		/*instances.push_back(TopLevelAccelerationStructure::CreateInstance(
			bottomAs_[instanceId], glm::mat4(1), instanceId, model.Procedural() ? 1 : 0));*/
		instanceId++;
	}

	// Create and copy instances buffer (do it in a separate one-time synchronous command buffer).
	BufferUtil::CreateDeviceBuffer(CommandPool(), "TLAS Instances", VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, instances, instancesBuffer_, instancesBufferMemory_);

	// Memory barrier for the bottom level acceleration structure builds.
	AccelerationStructure::MemoryBarrier(commandBuffer);
	
	topAs_.emplace_back(*deviceProcedures_, *rayTracingProperties_, instancesBuffer_->GetDeviceAddress(), static_cast<uint32_t>(instances.size()));

	// Allocate the structure memory.
	const auto total = GetTotalRequirements(topAs_);

	topBuffer_.reset(new Buffer(Device(), total.accelerationStructureSize, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR));
	topBufferMemory_.reset(new DeviceMemory(topBuffer_->AllocateMemory(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)));

	topScratchBuffer_.reset(new Buffer(Device(), total.buildScratchSize, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT));
	topScratchBufferMemory_.reset(new DeviceMemory(topScratchBuffer_->AllocateMemory(VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)));

	
	debugUtils.SetObjectName(topBuffer_->Handle(), "TLAS Buffer");
	debugUtils.SetObjectName(topBufferMemory_->Handle(), "TLAS Memory");
	debugUtils.SetObjectName(topScratchBuffer_->Handle(), "TLAS Scratch Buffer");
	debugUtils.SetObjectName(topScratchBufferMemory_->Handle(), "TLAS Scratch Memory");
	debugUtils.SetObjectName(instancesBuffer_->Handle(), "TLAS Instances Buffer");
	debugUtils.SetObjectName(instancesBufferMemory_->Handle(), "TLAS Instances Memory");

	// Generate the structures.
	topAs_[0].Generate(commandBuffer, *topScratchBuffer_, 0, *topBuffer_, 0);

	debugUtils.SetObjectName(topAs_[0].Handle(), "TLAS");
}

void Application::CreateOutputImage()
{
	const auto extent = SwapChain().Extent();
	const auto format = SwapChain().Format();
	const auto tiling = VK_IMAGE_TILING_OPTIMAL;

	accumulationImage_.reset(new Image(Device(), extent, VK_FORMAT_R32G32B32A32_SFLOAT, VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_STORAGE_BIT));
	accumulationImageMemory_.reset(new DeviceMemory(accumulationImage_->AllocateMemory(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)));
	accumulationImageView_.reset(new ImageView(Device(), accumulationImage_->Handle(), VK_FORMAT_R32G32B32A32_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT));

	outputImage_.reset(new Image(Device(), extent, format, tiling, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT));
	outputImageMemory_.reset(new DeviceMemory(outputImage_->AllocateMemory(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)));
	outputImageView_.reset(new ImageView(Device(), outputImage_->Handle(), format, VK_IMAGE_ASPECT_COLOR_BIT));

	const auto& debugUtils = Device().DebugUtils();
	
	debugUtils.SetObjectName(accumulationImage_->Handle(), "Accumulation Image");
	debugUtils.SetObjectName(accumulationImageMemory_->Handle(), "Accumulation Image Memory");
	debugUtils.SetObjectName(accumulationImageView_->Handle(), "Accumulation ImageView");
	
	debugUtils.SetObjectName(outputImage_->Handle(), "Output Image");
	debugUtils.SetObjectName(outputImageMemory_->Handle(), "Output Image Memory");
	debugUtils.SetObjectName(outputImageView_->Handle(), "Output ImageView");

}

void Application::SaveOutputPng(const std::string& path)
{
	if (!outputImage_)
	{
		Throw(std::runtime_error("cannot save PNG without an output image"));
	}

	const auto extent = outputImage_->Extent();
	VkDeviceSize bytesPerPixel = 0;
	switch (outputImage_->Format())
	{
	case VK_FORMAT_R8G8B8A8_UNORM:
	case VK_FORMAT_R8G8B8A8_SRGB:
	case VK_FORMAT_B8G8R8A8_UNORM:
	case VK_FORMAT_B8G8R8A8_SRGB:
		bytesPerPixel = 4;
		break;
	case VK_FORMAT_R32G32B32A32_SFLOAT:
		bytesPerPixel = 16;
		break;
	default:
		Throw(std::runtime_error("unsupported output image format for PNG export"));
	}

	const VkDeviceSize bufferSize = static_cast<VkDeviceSize>(extent.width) * extent.height * bytesPerPixel;

	Buffer stagingBuffer(Device(), bufferSize, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
	auto stagingMemory = stagingBuffer.AllocateMemory(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);

	SingleTimeCommands::Submit(CommandPool(), [this, &stagingBuffer, extent](VkCommandBuffer commandBuffer)
	{
		VkBufferImageCopy region = {};
		region.bufferOffset = 0;
		region.bufferRowLength = 0;
		region.bufferImageHeight = 0;
		region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
		region.imageSubresource.mipLevel = 0;
		region.imageSubresource.baseArrayLayer = 0;
		region.imageSubresource.layerCount = 1;
		region.imageOffset = { 0, 0, 0 };
		region.imageExtent = { extent.width, extent.height, 1 };

		vkCmdCopyImageToBuffer(
			commandBuffer,
			outputImage_->Handle(),
			VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
			stagingBuffer.Handle(),
			1,
			&region);
	});

	const auto* mappedData = static_cast<const std::uint8_t*>(stagingMemory.Map(0, bufferSize));
	std::vector<std::uint8_t> rgbaPixels(static_cast<size_t>(extent.width) * extent.height * 4);

	switch (outputImage_->Format())
	{
	case VK_FORMAT_R8G8B8A8_UNORM:
	case VK_FORMAT_R8G8B8A8_SRGB:
		std::copy(mappedData, mappedData + bufferSize, rgbaPixels.begin());
		for (size_t i = 3; i < rgbaPixels.size(); i += 4)
		{
			rgbaPixels[i] = 255;
		}
		break;
	case VK_FORMAT_B8G8R8A8_UNORM:
	case VK_FORMAT_B8G8R8A8_SRGB:
		for (size_t i = 0; i < rgbaPixels.size(); i += 4)
		{
			rgbaPixels[i + 0] = mappedData[i + 2];
			rgbaPixels[i + 1] = mappedData[i + 1];
			rgbaPixels[i + 2] = mappedData[i + 0];
			rgbaPixels[i + 3] = 255;
		}
		break;
	case VK_FORMAT_R32G32B32A32_SFLOAT:
		{
			const auto* floatPixels = reinterpret_cast<const float*>(mappedData);
			for (size_t i = 0, j = 0; i < rgbaPixels.size(); i += 4, j += 4)
			{
				rgbaPixels[i + 0] = FloatToByte(floatPixels[j + 0]);
				rgbaPixels[i + 1] = FloatToByte(floatPixels[j + 1]);
				rgbaPixels[i + 2] = FloatToByte(floatPixels[j + 2]);
				rgbaPixels[i + 3] = 255;
			}
		}
		break;
	default:
		stagingMemory.Unmap();
		Throw(std::runtime_error("unsupported output image format for PNG export"));
	}

	stagingMemory.Unmap();
	Utilities::WritePng(path, extent.width, extent.height, rgbaPixels);
	std::cout << "Saved PNG: " << path << std::endl;
}

void Application::SaveCohortTiming()
{
	if (cohortTimingPool_ == VK_NULL_HANDLE) return;
	std::cout << "COHORT_GPU_WINDOW_END_US " << std::chrono::duration_cast<std::chrono::microseconds>(
		std::chrono::system_clock::now().time_since_epoch()).count() << std::endl;
	std::vector<uint64_t> ticks(CohortTimingSamples * 2);
	if (vkGetQueryPoolResults(Device().Handle(), cohortTimingPool_, 0, ticks.size(),
		ticks.size() * sizeof(uint64_t), ticks.data(), sizeof(uint64_t),
		VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) != VK_SUCCESS)
		Throw(std::runtime_error("cannot read cohort timestamps"));
	std::ofstream output(std::getenv("RT_COHORT_TIMING_OUTPUT"));
	if (!output) Throw(std::runtime_error("cannot open cohort timing output"));
	output << "sample,start_tick,end_tick,duration_ns,timestamp_period_ns,valid_bits,dispatch_count\n";
	const uint64_t mask = cohortTimestampBits_ >= 64 ? ~uint64_t(0) :
		(uint64_t(1) << cohortTimestampBits_) - 1;
	for (uint32_t i = 0; i < CohortTimingSamples; ++i)
		output << i << ',' << ticks[2*i] << ',' << ticks[2*i+1] << ','
			<< double((ticks[2*i+1] - ticks[2*i]) & mask) * cohortTimestampPeriod_
			<< ',' << cohortTimestampPeriod_ << ',' << cohortTimestampBits_ << ',' << cohortTimingBatch_ << '\n';
	if (!output) Throw(std::runtime_error("cannot write cohort timing output"));
	std::cout << "Saved cohort GPU timing" << std::endl;
}

void Application::SaveImageProbe()
{
	const char* path = std::getenv("RT_IMAGE_PROBE_OUTPUT");
	if (!path || !path[0]) Throw(std::runtime_error("image probe requires RT_IMAGE_PROBE_OUTPUT"));
	const auto extent = outputImage_->Extent();
	if (outputImage_->Format() != VK_FORMAT_R32G32B32A32_SFLOAT)
		Throw(std::runtime_error("image probe requires RGBA32F"));
	const VkDeviceSize bytes = VkDeviceSize(extent.width) * extent.height * 16;
	Buffer staging(Device(), bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
	auto memory = staging.AllocateMemory(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
	SingleTimeCommands::Submit(CommandPool(), [this, &staging, extent](VkCommandBuffer cmd) {
		VkBufferImageCopy region{};
		region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
		region.imageSubresource.layerCount = 1;
		region.imageExtent = {extent.width, extent.height, 1};
		vkCmdCopyImageToBuffer(cmd, outputImage_->Handle(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
			staging.Handle(), 1, &region);
	});
	const auto* data = static_cast<const char*>(memory.Map(0, bytes));
	std::ofstream output(path, std::ios::binary);
	output.write(data, bytes);
	memory.Unmap();
	if (!output) Throw(std::runtime_error("failed to write image probe"));
	std::cout << "Saved image probe: " << path << std::endl;
}

void Application::SaveCohortProbeCsv(const std::string& path)
{
	if (!outputImage_ || outputImage_->Format() != VK_FORMAT_R32G32B32A32_SFLOAT)
	{
		Throw(std::runtime_error("cohort probe requires an rgba32f output image"));
	}

	const auto extent = outputImage_->Extent();
	if (extent.width != CohortProbeWidth || extent.height < CohortProbeRows)
	{
		Throw(std::runtime_error("cohort probe requires a 32x4 output image"));
	}

	const VkDeviceSize bufferSize = static_cast<VkDeviceSize>(extent.width) * extent.height * 16;
	Buffer stagingBuffer(Device(), bufferSize, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
	auto stagingMemory = stagingBuffer.AllocateMemory(
		VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);

	SingleTimeCommands::Submit(CommandPool(), [this, &stagingBuffer, extent](VkCommandBuffer commandBuffer)
	{
		VkBufferImageCopy region = {};
		region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
		region.imageSubresource.layerCount = 1;
		region.imageExtent = {extent.width, extent.height, 1};
		vkCmdCopyImageToBuffer(commandBuffer, outputImage_->Handle(),
			VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, stagingBuffer.Handle(), 1, &region);
	});

	const auto* pixels = static_cast<const float*>(stagingMemory.Map(0, bufferSize));
	auto word = [pixels, extent](const uint32_t x, const uint32_t y, const uint32_t component)
	{
		std::uint32_t value = 0;
		const size_t index = (static_cast<size_t>(y) * extent.width + x) * 4 + component;
		std::memcpy(&value, pixels + index, sizeof(value));
		return value;
	};
	auto clock = [&word](const uint32_t x, const uint32_t y, const uint32_t component)
	{
		return static_cast<std::uint64_t>(word(x, y, component)) |
			(static_cast<std::uint64_t>(word(x, y, component + 1)) << 32u);
	};

	std::ofstream output(path);
	if (!output)
	{
		stagingMemory.Unmap();
		Throw(std::runtime_error("failed to open cohort probe output: " + path));
	}
	output << "launch_x,lane,cohort,begin_time,end_time,mid0_time,mid1_time,"
		"boundary_time,boundary_stage,raygen_sm,raygen_warp,boundary_sm,"
		"boundary_warp,checksum16\n";
	for (uint32_t x = 0; x < CohortProbeWidth; ++x)
	{
		const uint32_t packedRaygen = word(x, 1, 3);
		const uint32_t packedBoundary = word(x, 2, 3);
		output << x << ',' << word(x, 1, 0) << ',' << word(x, 1, 1) << ','
			<< clock(x, 0, 0) << ',' << clock(x, 0, 2) << ','
			<< clock(x, 3, 0) << ',' << clock(x, 3, 2) << ','
			<< clock(x, 2, 0) << ',' << word(x, 2, 2) << ','
			<< word(x, 1, 2) << ',' << (packedRaygen & 0xffffu) << ','
			<< (packedBoundary & 0xffffu) << ',' << (packedBoundary >> 16u) << ','
			<< (packedRaygen >> 16u) << '\n';
	}
	output.close();
	stagingMemory.Unmap();
	std::cout << "Saved cohort probe: " << path << std::endl;
}

}
