#include "RayTracingPipeline.hpp"
#include "DeviceProcedures.hpp"
#include "TopLevelAccelerationStructure.hpp"
#include "Assets/Scene.hpp"
#include "Assets/UniformBuffer.hpp"
#include "Utilities/Exception.hpp"
#include "Vulkan/Buffer.hpp"
#include "Vulkan/Device.hpp"
#include "Vulkan/DescriptorBinding.hpp"
#include "Vulkan/DescriptorSetManager.hpp"
#include "Vulkan/DescriptorSets.hpp"
#include "Vulkan/ImageView.hpp"
#include "Vulkan/PipelineLayout.hpp"
#include "Vulkan/ShaderModule.hpp"
#include "Vulkan/SwapChain.hpp"
#include <vulkan/vulkan_sim_rtcore.h>
#include <cstdlib>
#include <cstring>
#include <cstdio>

namespace Vulkan::RayTracing {

namespace
{
	constexpr uint32_t MaxTextureSamplers = 256;
}

RayTracingPipeline::RayTracingPipeline(
	const DeviceProcedures& deviceProcedures,
	const SwapChain& swapChain,
	const TopLevelAccelerationStructure& accelerationStructure,
	const ImageView& accumulationImageView,
	const ImageView& outputImageView,
	const std::vector<Assets::UniformBuffer>& uniformBuffers,
	const Assets::Scene& scene,
	const uint32_t shaderType) :
	swapChain_(swapChain)
{
	// Create descriptor pool/sets.
	const auto& device = swapChain.Device();
	std::vector<DescriptorBinding> descriptorBindings =
	{
		// Top level acceleration structure.
		{0, 1, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR},

		// Image accumulation & output
		{1, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_RAYGEN_BIT_KHR},
		{2, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_RAYGEN_BIT_KHR},

		// Camera information & co
		{3, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_MISS_BIT_KHR},

		// Vertex buffer, Index buffer, Material buffer, Offset buffer
		{4, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR},
		{5, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR},
		{6, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR},
		{7, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR},

		// Textures and image samplers
		{8, MaxTextureSamplers, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR},

		// The Procedural buffer.
		{9, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_INTERSECTION_BIT_KHR},

		// Box Procedural buffer.
		{10, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_INTERSECTION_BIT_KHR},

		// Cylinder Procedural buffer.
		{11, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_INTERSECTION_BIT_KHR},

		// Mandelbulb Procedural buffer.
		// {12, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_INTERSECTION_BIT_KHR}
	};

    const bool stageTiming = (std::getenv("LUMIBENCH_STAGE_TIMING") && std::strcmp(std::getenv("LUMIBENCH_STAGE_TIMING"), "1") == 0);
    // O-only fixture probe: round shaders are supplied by the isolated test assets.
    // Existing 16 slots hold trace=0, up to 14 callbacks, and terminal miss=15.
    const bool roundTiming = std::getenv("LUMIBENCH_ROUND_TIMING") && std::strcmp(std::getenv("LUMIBENCH_ROUND_TIMING"), "1") == 0;
    if (roundTiming && !stageTiming) throw std::runtime_error("Round timing requires STAGE_TIMING=1");
    if (stageTiming) {
        if (shaderType != (roundTiming ? 5 : 0) || (!std::getenv("LUMIBENCH_GPU_TIMING") || std::strcmp(std::getenv("LUMIBENCH_GPU_TIMING"), "1") != 0))
            throw std::runtime_error("Timing requires GPU_TIMING=1 and shader-type 0 (stages) or 5 (rounds)");
        stageBytes_ = size_t(swapChain.Extent().width) * swapChain.Extent().height * 16 * 48;
        stageBuffer_.reset(new Buffer(device, stageBytes_, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT));
        stageMemory_.reset(new DeviceMemory(stageBuffer_->AllocateMemory(
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)));
        void* memory = stageMemory_->Map(0, stageBytes_);
        std::memset(memory, 0, stageBytes_); stageMemory_->Unmap();
        descriptorBindings.push_back({12, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            VK_SHADER_STAGE_RAYGEN_BIT_KHR | (roundTiming ? VK_SHADER_STAGE_ANY_HIT_BIT_KHR | VK_SHADER_STAGE_MISS_BIT_KHR : 0u)});
    }

	descriptorSetManager_.reset(new DescriptorSetManager(device, descriptorBindings, uniformBuffers.size()));

	auto& descriptorSets = descriptorSetManager_->DescriptorSets();

	for (uint32_t i = 0; i != swapChain.Images().size(); ++i)
	{
		// Top level acceleration structure.
		const auto accelerationStructureHandle = accelerationStructure.Handle();
		VkWriteDescriptorSetAccelerationStructureKHR structureInfo = {};
		structureInfo.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
		structureInfo.pNext = nullptr;
		structureInfo.accelerationStructureCount = 1;
		structureInfo.pAccelerationStructures = &accelerationStructureHandle;

		// Accumulation image
		VkDescriptorImageInfo accumulationImageInfo = {};
		accumulationImageInfo.imageView = accumulationImageView.Handle();
		accumulationImageInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

		// Output image
		VkDescriptorImageInfo outputImageInfo = {};
		outputImageInfo.imageView = outputImageView.Handle();
		outputImageInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

		// Uniform buffer
		VkDescriptorBufferInfo uniformBufferInfo = {};
		uniformBufferInfo.buffer = uniformBuffers[i].Buffer().Handle();
		uniformBufferInfo.range = VK_WHOLE_SIZE;

		// Vertex buffer
		VkDescriptorBufferInfo vertexBufferInfo = {};
		vertexBufferInfo.buffer = scene.VertexBuffer().Handle();
		vertexBufferInfo.range = VK_WHOLE_SIZE;

		// Index buffer
		VkDescriptorBufferInfo indexBufferInfo = {};
		indexBufferInfo.buffer = scene.IndexBuffer().Handle();
		indexBufferInfo.range = VK_WHOLE_SIZE;

		// Material buffer
		VkDescriptorBufferInfo materialBufferInfo = {};
		materialBufferInfo.buffer = scene.MaterialBuffer().Handle();
		materialBufferInfo.range = VK_WHOLE_SIZE;

		// Offsets buffer
		VkDescriptorBufferInfo offsetsBufferInfo = {};
		offsetsBufferInfo.buffer = scene.OffsetsBuffer().Handle();
		offsetsBufferInfo.range = VK_WHOLE_SIZE;

		// Image and texture samplers.
		std::vector<VkDescriptorImageInfo> imageInfos(MaxTextureSamplers);
		const auto textureViews = scene.TextureImageViews();
		const auto textureSamplers = scene.TextureSamplers();
		const VkImageView fallbackView = textureViews.front();
		const VkSampler fallbackSampler = textureSamplers.front();

		for (size_t t = 0; t != imageInfos.size(); ++t)
		{
			auto& imageInfo = imageInfos[t];
			imageInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
			if (t < textureViews.size())
			{
				imageInfo.imageView = textureViews[t];
				imageInfo.sampler = textureSamplers[t];
			}
			else
			{
				imageInfo.imageView = fallbackView;
				imageInfo.sampler = fallbackSampler;
			}
		}

		std::vector<VkWriteDescriptorSet> descriptorWrites =
		{
			descriptorSets.Bind(i, 0, structureInfo),
			descriptorSets.Bind(i, 1, accumulationImageInfo),
			descriptorSets.Bind(i, 2, outputImageInfo),
			descriptorSets.Bind(i, 3, uniformBufferInfo),
			descriptorSets.Bind(i, 4, vertexBufferInfo),
			descriptorSets.Bind(i, 5, indexBufferInfo),
			descriptorSets.Bind(i, 6, materialBufferInfo),
			descriptorSets.Bind(i, 7, offsetsBufferInfo),
			descriptorSets.Bind(i, 8, *imageInfos.data(), static_cast<uint32_t>(imageInfos.size()))
		};

		#ifdef USE_PROCEDURALS
		// Procedural buffer (optional)
		VkDescriptorBufferInfo proceduralBufferInfo = {};
		
		if (scene.HasProcedurals())
		{
			proceduralBufferInfo.buffer = scene.ProceduralBuffer().Handle();
			proceduralBufferInfo.range = VK_WHOLE_SIZE;

			descriptorWrites.push_back(descriptorSets.Bind(i, 9, proceduralBufferInfo));
		}
		#endif

		// Procedural Cube buffer (optional)
		VkDescriptorBufferInfo proceduralCubeBufferInfo = {};

		if (scene.HasProceduralCubes())
		{
			proceduralCubeBufferInfo.buffer = scene.ProceduralCubeBuffer().Handle();
			proceduralCubeBufferInfo.range = VK_WHOLE_SIZE;

			descriptorWrites.push_back(descriptorSets.Bind(i, 10, proceduralCubeBufferInfo));
		}

		// Procedural Cylinder buffer (optional)
		VkDescriptorBufferInfo proceduralCylinderBufferInfo = {};

		if (scene.HasProceduralCylinder())
		{
			proceduralCylinderBufferInfo.buffer = scene.ProceduralCylinderBuffer().Handle();
			proceduralCylinderBufferInfo.range = VK_WHOLE_SIZE;

			descriptorWrites.push_back(descriptorSets.Bind(i, 11, proceduralCylinderBufferInfo));
		}

		// Procedural Mandelbulb buffer (optional)
		// VkDescriptorBufferInfo proceduralMandelbulbBufferInfo = {};

		// if (scene.HasProceduralMandelbulb())
		// {
		// 	proceduralMandelbulbBufferInfo.buffer = scene.ProceduralMandelbulbBuffer().Handle();
		// 	proceduralMandelbulbBufferInfo.range = VK_WHOLE_SIZE;

		// 	descriptorWrites.push_back(descriptorSets.Bind(i, 12, proceduralMandelbulbBufferInfo));
		// }

        VkDescriptorBufferInfo stageInfo{};
        if (stageTiming) {
            stageInfo.buffer = stageBuffer_->Handle(); stageInfo.range = stageBytes_;
            descriptorWrites.push_back(descriptorSets.Bind(i, 12, stageInfo));
        }
		descriptorSets.UpdateDescriptors(i, descriptorWrites);
	}

	pipelineLayout_.reset(new class PipelineLayout(device, descriptorSetManager_->DescriptorSetLayout()));

	// Load shaders.
	ShaderModule* rayGenShader; 
	ShaderModule* closestHitShader;
	ShaderModule* anyhitShader = NULL;
	std::vector<ShaderModule*> callableShaders;
	const char* missShaderPath = (stageTiming && !roundTiming) ? "../assets/shaders/RayTracing.rmiss.stage.spv" : "../assets/shaders/RayTracing.rmiss.spv";
	const char* proceduralClosestHitPath = "../assets/shaders/RayTracing.Procedural.rchit.spv";
	const char* proceduralIntersectionPath = "../assets/shaders/RayTracing.Procedural.rint.spv";
	switch (shaderType) {
		case 0:
			printf("RTV: Using regular path tracing shaders.\n");
			rayGenShader = new ShaderModule(device, stageTiming ? "../assets/shaders/RayTracing.rgen.stage.spv" : "../assets/shaders/RayTracing.rgen.spv");
			closestHitShader = new ShaderModule(device, stageTiming ? "../assets/shaders/RayTracing.rchit.stage.spv" : "../assets/shaders/RayTracing.rchit.spv");
			break;
		case 1:
			printf("RTV: Using primary + shadow shader with default light sources.\n");
			rayGenShader = new ShaderModule(device, "../assets/shaders/TraceShadow.rgen.spv");
			closestHitShader = new ShaderModule(device, "../assets/shaders/TraceShadow.rchit.spv");
			break;
		case 2:
			printf("RTV: Using primary + AO shader.\n");
			rayGenShader = new ShaderModule(device, "../assets/shaders/TraceAO.rgen.spv");
			closestHitShader = new ShaderModule(device, "../assets/shaders/TraceShadow.rchit.spv");
			break;
		case 3:
			printf("RTV: Using primary + shadow + AO shader.\n");
			rayGenShader = new ShaderModule(device, "../assets/shaders/TraceAnyhit.rgen.spv");
			closestHitShader = new ShaderModule(device, "../assets/shaders/TraceShadow.rchit.spv");
			break;
		case 4:
			printf("RTV: Using foveated rendering shader.\n");
			rayGenShader = new ShaderModule(device, "../assets/shaders/TraceFoveated.rgen.spv");
			closestHitShader = new ShaderModule(device, "../assets/shaders/RayTracing.rchit.spv");
			break;
		case 5:
			printf("RTV: Using anyhit shader.\n");
			rayGenShader = new ShaderModule(device, "../assets/shaders/TraceTree.rgen.spv");
			closestHitShader = new ShaderModule(device, "../assets/shaders/RayTracing.rchit.spv");
			anyhitShader = new ShaderModule(device, "../assets/shaders/TraceTree.rahit.spv");
			break;
		case 6:
			printf("RTV: Using anyhit ignore validation shader.\n");
			rayGenShader = new ShaderModule(device, "../assets/shaders/TraceTree.rgen.spv");
			closestHitShader = new ShaderModule(device, "../assets/shaders/RayTracing.rchit.spv");
			anyhitShader = new ShaderModule(device, "../assets/shaders/TraceIgnore.rahit.spv");
			break;
		case 7:
			printf("RTV: Using anyhit terminate validation shader.\n");
			rayGenShader = new ShaderModule(device, "../assets/shaders/TraceTree.rgen.spv");
			closestHitShader = new ShaderModule(device, "../assets/shaders/RayTracing.rchit.spv");
			anyhitShader = new ShaderModule(device, "../assets/shaders/TraceTerminate.rahit.spv");
			break;
		case 8:
			printf("RTV: Using recursive closest-hit to child-miss validation shader.\n");
			rayGenShader = new ShaderModule(device, "../assets/shaders/TraceRecursive.rgen.spv");
			closestHitShader = new ShaderModule(device, "../assets/shaders/TraceRecursiveChildMiss.rchit.spv");
			break;
		case 9:
			printf("RTV: Using recursive closest-hit to child-hit validation shader.\n");
			rayGenShader = new ShaderModule(device, "../assets/shaders/TraceRecursive.rgen.spv");
			closestHitShader = new ShaderModule(device, "../assets/shaders/TraceRecursiveChildHit.rchit.spv");
			break;
		case 10:
			printf("RTV: Using recursive miss to child-miss validation shader.\n");
			rayGenShader = new ShaderModule(device, "../assets/shaders/TraceRecursiveMiss.rgen.spv");
			closestHitShader = new ShaderModule(device, "../assets/shaders/TraceRecursiveChildHit.rchit.spv");
			missShaderPath = "../assets/shaders/TraceRecursiveMiss.rmiss.spv";
			break;
		case 11:
			printf("RTV: Using recursive trace-depth overflow validation shader.\n");
			rayGenShader = new ShaderModule(device, "../assets/shaders/TraceRecursive.rgen.spv");
			closestHitShader = new ShaderModule(device, "../assets/shaders/TraceRecursiveDepthOverflow.rchit.spv");
			break;
		case 12:
			printf("RTV: Using ray-generation callable validation shaders.\n");
			rayGenShader = new ShaderModule(device, "../assets/shaders/TraceCallable.rgen.spv");
			closestHitShader = new ShaderModule(device, "../assets/shaders/RayTracing.rchit.spv");
			callableShaders.push_back(new ShaderModule(device, "../assets/shaders/TraceCallablePrimary.rcall.spv"));
			break;
		case 13:
			printf("RTV: Using closest-hit callable validation shaders.\n");
			rayGenShader = new ShaderModule(device, "../assets/shaders/TraceRecursive.rgen.spv");
			closestHitShader = new ShaderModule(device, "../assets/shaders/TraceCallable.rchit.spv");
			callableShaders.push_back(new ShaderModule(device, "../assets/shaders/TraceCallablePrimary.rcall.spv"));
			break;
		case 14:
			printf("RTV: Using miss callable validation shaders.\n");
			rayGenShader = new ShaderModule(device, "../assets/shaders/TraceRecursiveMiss.rgen.spv");
			closestHitShader = new ShaderModule(device, "../assets/shaders/RayTracing.rchit.spv");
			missShaderPath = "../assets/shaders/TraceCallable.rmiss.spv";
			callableShaders.push_back(new ShaderModule(device, "../assets/shaders/TraceCallablePrimary.rcall.spv"));
			break;
		case 15:
			printf("RTV: Using nested callable validation shaders.\n");
			rayGenShader = new ShaderModule(device, "../assets/shaders/TraceCallableNested.rgen.spv");
			closestHitShader = new ShaderModule(device, "../assets/shaders/RayTracing.rchit.spv");
			callableShaders.push_back(new ShaderModule(device, "../assets/shaders/TraceCallableNested0.rcall.spv"));
			callableShaders.push_back(new ShaderModule(device, "../assets/shaders/TraceCallableNested1.rcall.spv"));
			break;
		case 16:
			printf("RTV: Using ReportIntersection validation without AnyHit.\n");
			rayGenShader = new ShaderModule(device, "../assets/shaders/TraceReport.rgen.spv");
			closestHitShader = new ShaderModule(device, "../assets/shaders/TraceReport.rchit.spv");
			missShaderPath = "../assets/shaders/TraceReport.rmiss.spv";
			proceduralClosestHitPath = "../assets/shaders/TraceReport.rchit.spv";
			proceduralIntersectionPath = "../assets/shaders/TraceReportSingle.rint.spv";
			break;
		case 17:
			printf("RTV: Using procedural AnyHit accept validation.\n");
			rayGenShader = new ShaderModule(device, "../assets/shaders/TraceReport.rgen.spv");
			closestHitShader = new ShaderModule(device, "../assets/shaders/TraceReport.rchit.spv");
			anyhitShader = new ShaderModule(device, "../assets/shaders/TraceReportAccept.rahit.spv");
			missShaderPath = "../assets/shaders/TraceReport.rmiss.spv";
			proceduralClosestHitPath = "../assets/shaders/TraceReport.rchit.spv";
			proceduralIntersectionPath = "../assets/shaders/TraceReportSingle.rint.spv";
			break;
		case 18:
			printf("RTV: Using procedural AnyHit ignore validation.\n");
			rayGenShader = new ShaderModule(device, "../assets/shaders/TraceReport.rgen.spv");
			closestHitShader = new ShaderModule(device, "../assets/shaders/TraceReport.rchit.spv");
			anyhitShader = new ShaderModule(device, "../assets/shaders/TraceIgnore.rahit.spv");
			missShaderPath = "../assets/shaders/TraceReport.rmiss.spv";
			proceduralClosestHitPath = "../assets/shaders/TraceReport.rchit.spv";
			proceduralIntersectionPath = "../assets/shaders/TraceReportSingle.rint.spv";
			break;
		case 19:
			printf("RTV: Using procedural AnyHit terminate validation.\n");
			rayGenShader = new ShaderModule(device, "../assets/shaders/TraceReport.rgen.spv");
			closestHitShader = new ShaderModule(device, "../assets/shaders/TraceReport.rchit.spv");
			anyhitShader = new ShaderModule(device, "../assets/shaders/TraceTerminate.rahit.spv");
			missShaderPath = "../assets/shaders/TraceReport.rmiss.spv";
			proceduralClosestHitPath = "../assets/shaders/TraceReport.rchit.spv";
			proceduralIntersectionPath = "../assets/shaders/TraceReportSingle.rint.spv";
			break;
		case 20:
			printf("RTV: Using multiple ReportIntersection closest-candidate validation.\n");
			rayGenShader = new ShaderModule(device, "../assets/shaders/TraceReport.rgen.spv");
			closestHitShader = new ShaderModule(device, "../assets/shaders/TraceReport.rchit.spv");
			missShaderPath = "../assets/shaders/TraceReport.rmiss.spv";
			proceduralClosestHitPath = "../assets/shaders/TraceReport.rchit.spv";
			proceduralIntersectionPath = "../assets/shaders/TraceReportMultiple.rint.spv";
			break;
		case 21:
			printf("RTV: Using per-lane divergent recursive-depth validation.\n");
			rayGenShader = new ShaderModule(device, "../assets/shaders/TraceDivergentDepth.rgen.spv");
			closestHitShader = new ShaderModule(device, "../assets/shaders/TraceDivergentDepth.rchit.spv");
			break;
		case 22:
			printf("RTV: Using sequential non-nested TraceRay validation.\n");
			rayGenShader = new ShaderModule(device, "../assets/shaders/TraceSequential.rgen.spv");
			closestHitShader = new ShaderModule(device, "../assets/shaders/TraceSequential.rchit.spv");
			missShaderPath = "../assets/shaders/TraceSequential.rmiss.spv";
			break;
		case 23:
			printf("RTV: Using continuation register-pressure validation.\n");
			rayGenShader = new ShaderModule(device, "../assets/shaders/TracePressure.rgen.spv");
			closestHitShader = new ShaderModule(device, "../assets/shaders/TracePressure.rchit.spv");
			break;
		case 24:
			printf("RTV: Using branch-local staged-reload validation.\n");
			rayGenShader = new ShaderModule(device, "../assets/shaders/TraceStagedPressure.rgen.spv");
			closestHitShader = new ShaderModule(device, "../assets/shaders/TracePressure.rchit.spv");
			break;
		case 25:
			printf("RTV: Using continuation save-batch pressure validation.\n");
			rayGenShader = new ShaderModule(device, "../assets/shaders/TraceSaveBatchPressure.rgen.spv");
			closestHitShader = new ShaderModule(device, "../assets/shaders/TracePressure.rchit.spv");
			break;
		case 26:
			printf("RTV: Using equal-distance procedural accept semantics.\n");
			rayGenShader = new ShaderModule(device, "../assets/shaders/TraceSemantic.rgen.spv");
			closestHitShader = new ShaderModule(device, "../assets/shaders/TraceEqual.rchit.spv");
			anyhitShader = new ShaderModule(device, "../assets/shaders/TraceEqualAccept.rahit.spv");
			missShaderPath = "../assets/shaders/TraceSemantic.rmiss.spv";
			proceduralClosestHitPath = "../assets/shaders/TraceEqual.rchit.spv";
			proceduralIntersectionPath = "../assets/shaders/TraceEqual.rint.spv";
			break;
		case 27:
			printf("RTV: Using equal-distance procedural ignore semantics.\n");
			rayGenShader = new ShaderModule(device, "../assets/shaders/TraceSemantic.rgen.spv");
			closestHitShader = new ShaderModule(device, "../assets/shaders/TraceEqual.rchit.spv");
			anyhitShader = new ShaderModule(device, "../assets/shaders/TraceEqualIgnoreSecond.rahit.spv");
			missShaderPath = "../assets/shaders/TraceSemantic.rmiss.spv";
			proceduralClosestHitPath = "../assets/shaders/TraceEqual.rchit.spv";
			proceduralIntersectionPath = "../assets/shaders/TraceEqual.rint.spv";
			break;
		case 28:
			printf("RTV: Using equal-distance procedural terminate semantics.\n");
			rayGenShader = new ShaderModule(device, "../assets/shaders/TraceSemantic.rgen.spv");
			closestHitShader = new ShaderModule(device, "../assets/shaders/TraceEqual.rchit.spv");
			anyhitShader = new ShaderModule(device, "../assets/shaders/TraceEqualTerminateSecond.rahit.spv");
			missShaderPath = "../assets/shaders/TraceSemantic.rmiss.spv";
			proceduralClosestHitPath = "../assets/shaders/TraceEqual.rchit.spv";
			proceduralIntersectionPath = "../assets/shaders/TraceEqual.rint.spv";
			break;
		case 29:
			printf("RTV: Using transformed multi-instance semantic validation.\n");
			rayGenShader = new ShaderModule(device, "../assets/shaders/TraceSemantic.rgen.spv");
			closestHitShader = new ShaderModule(device, "../assets/shaders/TraceInstance.rchit.spv");
			anyhitShader = new ShaderModule(device, "../assets/shaders/TraceInstance.rahit.spv");
			missShaderPath = "../assets/shaders/TraceSemantic.rmiss.spv";
			break;
		default:
			printf("Unrecognized shader type: %d\n", shaderType);
			break;
	}
	const ShaderModule missShader(device, missShaderPath);
	#ifdef USE_PROCEDURALS
	const ShaderModule proceduralClosestHitShader(device, proceduralClosestHitPath);
	const ShaderModule proceduralIntersectionShader(device, proceduralIntersectionPath);
	const ShaderModule proceduralCubeClosestHitShader(device, "../assets/shaders/RayTracing.ProceduralCube.rchit.spv");
	const ShaderModule proceduralCubeIntersectionShader(device, "../assets/shaders/RayTracing.ProceduralCube.rint.spv");
	const ShaderModule proceduralCylinderClosestHitShader(device, "../assets/shaders/RayTracing.ProceduralCylinder.rchit.spv");
	const ShaderModule proceduralCylinderIntersectionShader(device, "../assets/shaders/RayTracing.ProceduralCylinder.rint.spv");
	// const ShaderModule proceduralMandelbulbClosestHitShader(device, "../assets/shaders/RayTracing.ProceduralMandelbulb.rchit.spv");
	// const ShaderModule proceduralMandelbulbIntersectionShader(device, "../assets/shaders/RayTracing.ProceduralMandelbulb.rint.spv");
	#endif

	std::vector<VkPipelineShaderStageCreateInfo> shaderStages =
	{
		rayGenShader->CreateShaderStage(VK_SHADER_STAGE_RAYGEN_BIT_KHR),
		missShader.CreateShaderStage(VK_SHADER_STAGE_MISS_BIT_KHR),
		closestHitShader->CreateShaderStage(VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR),
		#ifdef USE_PROCEDURALS
		proceduralClosestHitShader.CreateShaderStage(VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR),
		proceduralCubeClosestHitShader.CreateShaderStage(VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR),
		proceduralCylinderClosestHitShader.CreateShaderStage(VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR),
		// proceduralMandelbulbClosestHitShader.CreateShaderStage(VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR),
		proceduralIntersectionShader.CreateShaderStage(VK_SHADER_STAGE_INTERSECTION_BIT_KHR),
		proceduralCubeIntersectionShader.CreateShaderStage(VK_SHADER_STAGE_INTERSECTION_BIT_KHR),
		proceduralCylinderIntersectionShader.CreateShaderStage(VK_SHADER_STAGE_INTERSECTION_BIT_KHR),
		// proceduralMandelbulbIntersectionShader.CreateShaderStage(VK_SHADER_STAGE_INTERSECTION_BIT_KHR),
		proceduralIntersectionShader.CreateShaderStage(VK_SHADER_STAGE_INTERSECTION_BIT_KHR)
		#endif
	};

	uint32_t anyhitStageIndex = VK_SHADER_UNUSED_KHR;
	if (anyhitShader != NULL) {
		anyhitStageIndex = static_cast<uint32_t>(shaderStages.size());
		shaderStages.push_back(
			anyhitShader->CreateShaderStage(VK_SHADER_STAGE_ANY_HIT_BIT_KHR)
		);
	}

	std::vector<uint32_t> callableStageIndexes;
	for (ShaderModule* callableShader : callableShaders) {
		callableStageIndexes.push_back(static_cast<uint32_t>(shaderStages.size()));
		shaderStages.push_back(
			callableShader->CreateShaderStage(VK_SHADER_STAGE_CALLABLE_BIT_KHR)
		);
	}

	// Shader groups
	VkRayTracingShaderGroupCreateInfoKHR rayGenGroupInfo = {};
	rayGenGroupInfo.sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR;
	rayGenGroupInfo.pNext = nullptr;
	rayGenGroupInfo.type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
	rayGenGroupInfo.generalShader = 0;
	rayGenGroupInfo.closestHitShader = VK_SHADER_UNUSED_KHR;
	rayGenGroupInfo.anyHitShader = VK_SHADER_UNUSED_KHR;
	rayGenGroupInfo.intersectionShader = VK_SHADER_UNUSED_KHR;
	rayGenIndex_ = 0;

	VkRayTracingShaderGroupCreateInfoKHR missGroupInfo = {};
	missGroupInfo.sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR;
	missGroupInfo.pNext = nullptr;
	missGroupInfo.type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
	missGroupInfo.generalShader = 1;
	missGroupInfo.closestHitShader = VK_SHADER_UNUSED_KHR;
	missGroupInfo.anyHitShader = VK_SHADER_UNUSED_KHR;
	missGroupInfo.intersectionShader = VK_SHADER_UNUSED_KHR;
	missIndex_ = 1;

	VkRayTracingShaderGroupCreateInfoKHR triangleHitGroupInfo = {};
	triangleHitGroupInfo.sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR;
	triangleHitGroupInfo.pNext = nullptr;
	triangleHitGroupInfo.type = VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR;
	triangleHitGroupInfo.generalShader = VK_SHADER_UNUSED_KHR;
	triangleHitGroupInfo.closestHitShader = 2;
	triangleHitGroupInfo.anyHitShader = anyhitStageIndex;
	triangleHitGroupInfo.intersectionShader = VK_SHADER_UNUSED_KHR;
	triangleHitGroupIndex_ = 2;

	printf("RTV: Anyhit shader: %d\n", triangleHitGroupInfo.anyHitShader);

	#ifdef USE_PROCEDURALS
	VkRayTracingShaderGroupCreateInfoKHR proceduralHitGroupInfo = {};
	proceduralHitGroupInfo.sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR;
	proceduralHitGroupInfo.pNext = nullptr;
	proceduralHitGroupInfo.type = VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR;
	proceduralHitGroupInfo.generalShader = VK_SHADER_UNUSED_KHR;
	proceduralHitGroupInfo.closestHitShader = 3;
	// Shader types 17-19 are the explicit procedural ReportIntersection +
	// AnyHit workloads.  The legacy triangle AnyHit workloads (types 5-7)
	// must not accidentally opt every procedural group into that candidate.
	proceduralHitGroupInfo.anyHitShader =
		((shaderType >= 17 && shaderType <= 19) ||
		 (shaderType >= 26 && shaderType <= 28))
			? anyhitStageIndex : VK_SHADER_UNUSED_KHR;
	proceduralHitGroupInfo.intersectionShader = 6;
	proceduralHitGroupIndex_ = 3;

	VkRayTracingShaderGroupCreateInfoKHR proceduralCubeHitGroupInfo = {};
	proceduralCubeHitGroupInfo.sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR;
	proceduralCubeHitGroupInfo.pNext = nullptr;
	proceduralCubeHitGroupInfo.type = VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR;
	proceduralCubeHitGroupInfo.generalShader = VK_SHADER_UNUSED_KHR;
	proceduralCubeHitGroupInfo.closestHitShader = 4;
	proceduralCubeHitGroupInfo.anyHitShader = VK_SHADER_UNUSED_KHR;
	proceduralCubeHitGroupInfo.intersectionShader = 7;
	proceduralCubeHitGroupIndex_ = 4;

	VkRayTracingShaderGroupCreateInfoKHR proceduralCylinderHitGroupInfo = {};
	proceduralCylinderHitGroupInfo.sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR;
	proceduralCylinderHitGroupInfo.pNext = nullptr;
	proceduralCylinderHitGroupInfo.type = VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR;
	proceduralCylinderHitGroupInfo.generalShader = VK_SHADER_UNUSED_KHR;
	proceduralCylinderHitGroupInfo.closestHitShader = 5;
	proceduralCylinderHitGroupInfo.anyHitShader = VK_SHADER_UNUSED_KHR;
	proceduralCylinderHitGroupInfo.intersectionShader = 8;
	proceduralCylinderHitGroupIndex_ = 5;

	// VkRayTracingShaderGroupCreateInfoKHR proceduralMandelbulbHitGroupInfo = {};
	// proceduralMandelbulbHitGroupInfo.sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR;
	// proceduralMandelbulbHitGroupInfo.pNext = nullptr;
	// proceduralMandelbulbHitGroupInfo.type = VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR;
	// proceduralMandelbulbHitGroupInfo.generalShader = VK_SHADER_UNUSED_KHR;
	// proceduralMandelbulbHitGroupInfo.closestHitShader = 6;
	// proceduralMandelbulbHitGroupInfo.anyHitShader = VK_SHADER_UNUSED_KHR;
	// proceduralMandelbulbHitGroupInfo.intersectionShader = 10;
	// proceduralMandelbulbHitGroupIndex_ = 6;
	#endif

	std::vector<VkRayTracingShaderGroupCreateInfoKHR> groups =
	{
		rayGenGroupInfo, 
		missGroupInfo, 
		triangleHitGroupInfo, 
		#ifdef USE_PROCEDURALS
		proceduralHitGroupInfo,
		proceduralCubeHitGroupInfo,
		proceduralCylinderHitGroupInfo,
		// proceduralMandelbulbHitGroupInfo
		#endif
	};

	for (const uint32_t callableStageIndex : callableStageIndexes) {
		VkRayTracingShaderGroupCreateInfoKHR callableGroupInfo = {};
		callableGroupInfo.sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR;
		callableGroupInfo.pNext = nullptr;
		callableGroupInfo.type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
		callableGroupInfo.generalShader = callableStageIndex;
		callableGroupInfo.closestHitShader = VK_SHADER_UNUSED_KHR;
		callableGroupInfo.anyHitShader = VK_SHADER_UNUSED_KHR;
		callableGroupInfo.intersectionShader = VK_SHADER_UNUSED_KHR;
		callableGroupIndexes_.push_back(static_cast<uint32_t>(groups.size()));
		groups.push_back(callableGroupInfo);
	}

	// Create graphic pipeline
	VkRayTracingPipelineCreateInfoKHR pipelineInfo = {};
	pipelineInfo.sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR;
	pipelineInfo.pNext = nullptr;
	VkVulkanSimRtcoreExecutionModeCreateInfo simulatorMode = {};
	if (const char* requestedMode = std::getenv(
			"VULKAN_SIM_RTCORE_EXECUTION_MODE"))
	{
		simulatorMode.sType =
			VK_STRUCTURE_TYPE_VULKAN_SIM_RTCORE_EXECUTION_MODE_CREATE_INFO;
		simulatorMode.pNext = nullptr;
		if (std::strcmp(requestedMode, "resident-megakernel") == 0)
			simulatorMode.executionMode =
				VK_VULKAN_SIM_RTCORE_EXECUTION_MODE_RESIDENT_MEGAKERNEL;
		else if (std::strcmp(requestedMode, "continuation-megakernel") == 0)
			simulatorMode.executionMode =
				VK_VULKAN_SIM_RTCORE_EXECUTION_MODE_CONTINUATION_MEGAKERNEL;
		else
			throw std::runtime_error(
				"Unsupported VULKAN_SIM_RTCORE_EXECUTION_MODE: " +
				std::string(requestedMode));
		pipelineInfo.pNext = &simulatorMode;
	}
	pipelineInfo.flags = 0;
	pipelineInfo.stageCount = static_cast<uint32_t>(shaderStages.size());
	pipelineInfo.pStages = shaderStages.data();
	pipelineInfo.groupCount = static_cast<uint32_t>(groups.size());
	pipelineInfo.pGroups = groups.data();
	pipelineInfo.maxPipelineRayRecursionDepth = shaderType == 21 ? 3 :
		((shaderType >= 8 && shaderType <= 11) ? 2 : 1);
	pipelineInfo.layout = pipelineLayout_->Handle();
	pipelineInfo.basePipelineHandle = nullptr;
	pipelineInfo.basePipelineIndex = 0;

	printf("RTV: Creating ray tracing pipeline...\n");
	Check(deviceProcedures.vkCreateRayTracingPipelinesKHR(device.Handle(), nullptr, nullptr, 1, &pipelineInfo, nullptr, &pipeline_), 
		"create ray tracing pipeline");

	// Pipeline creation retains the compiled shaders; release temporary modules.
	delete rayGenShader;
	delete closestHitShader;
	delete anyhitShader;
	for (ShaderModule* shader : callableShaders) delete shader;
}

void RayTracingPipeline::DumpStageTiming(uint64_t dispatch) {
    if (!stageMemory_) return;
    auto* words = static_cast<uint32_t*>(stageMemory_->Map(0, stageBytes_));
    for (size_t i = 0; i < stageBytes_/48; ++i) {
        const auto* r = words + i*12;
        if (!r[11]) continue;
        auto clock = [&](unsigned n) { return uint64_t(r[n]) | (uint64_t(r[n+1]) << 32); };
        printf("NATIVE_STAGE dispatch=%llu pixel=%zu sample=%u bounce=%u kind=%u t0=%llu t1=%llu t2=%llu t3=%llu\n",
               (unsigned long long)dispatch, i/16, r[8], r[9], r[10],
               (unsigned long long)clock(0), (unsigned long long)clock(2),
               (unsigned long long)clock(4), (unsigned long long)clock(6));
    }
    std::memset(words, 0, stageBytes_); stageMemory_->Unmap();
}

RayTracingPipeline::~RayTracingPipeline()
{
	if (pipeline_ != nullptr)
	{
		printf("RTV: Destroying ray tracing pipeline...\n");
		vkDestroyPipeline(swapChain_.Device().Handle(), pipeline_, nullptr);
		pipeline_ = nullptr;
	}

	pipelineLayout_.reset();
	descriptorSetManager_.reset();
}

VkDescriptorSet RayTracingPipeline::DescriptorSet(const uint32_t index) const
{
	return descriptorSetManager_->DescriptorSets().Handle(index);
}

}
