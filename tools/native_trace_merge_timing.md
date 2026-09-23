# Native TraceRay call-site timing comparison

Default-off verification only; no Simulator scheduling changes.

## Variants

- Type 28: unchanged instrumented two-branch probe, including shader clocks and SM/warp identity writes.
- Type 30: two equivalent TraceRay functions called from mutually exclusive branches, with no shader clocks or SM/warp identity reads.
- Type 31: explicitly calls the common TraceRay function for all 32 invocations.

Types 30/31 use identical hit/miss shaders and output code. Each hit/miss shader writes its result stage and modifies the payload; raygen stores the returned payload. The runner checks all lane identities, branch membership, stages and payload results. Type 28 retains its original diagnostic output and is compared on lane/stage results, not raw clock bytes. Thus type 28 versus 30 measures removal of the instrumentation package, not an isolated clock-instruction cost.

All invocations trace the same opaque camera-center ray. This intentionally offers an easy duplicate-call optimization opportunity; it does not represent general heterogeneous shader bodies or payload layouts.

## Measurement

`RT_COHORT_TIMING_OUTPUT=<csv>` enables an external Vulkan timestamp query pool for cohort probes only. Use a single offscreen frame. The application records 64 untimed warmup dispatches and 256 individually timed dispatches of 32x1 rays. Shader-write barriers order repeated writes. Each measured interval uses a draining timestamp and an execution barrier before dispatch, then a completion timestamp after dispatch. It includes the common synchronization/dispatch overhead; excludes scene loading, pipeline creation, AS build, host readback and image copying. Timestamp period and valid bits are recorded; nanoseconds must not be relabeled SM cycles.

The primary statistic is the median of per-process medians, with the range of those medians. Per-sample CSVs preserve variability. Variant order rotates by process repetition to reduce order bias. Clock frequencies are not locked. Sixty-four warmups establish reuse of the ray path, not guaranteed thermal or power steady state. These are warm-cache small-dispatch measurements, not cold primary-ray latency, large-workload throughput, or complete application runtime.

The runner refuses other compute processes before and after each run and records GPU telemetry. This is not exclusive device reservation and cannot exclude short-lived interference or graphics processes between checks.

## Run

From the RayTracingInVulkan repository:

```sh
cmake -S . -B build/linux
cmake --build build/linux -j 12
python3 -m unittest discover -s tools -p 'test_native*py'
python3 tools/run_native_trace_merge_timing.py --output-dir build/linux/trace-merge-NEW
```

Default matrix: scenes 5/9/10, A masks 8/16/24, three process repetitions, all three variants. Use a fresh output directory. The NVIDIA ICD is selected explicitly. Existing native cohort probes continue to launch one dispatch unless the timing environment variable is set.

## Interpretation limits

Validate SPIR-V and count `OpTraceRayKHR` and `OpReadClockKHR`. Two SPIR-V calls show the frontend retained separate sites, not that the NVIDIA backend did so. Equal timing does not prove merging; faster common-call timing does not prove why the split version is slower. Definitive native call merging requires driver machine-code or equivalent control-flow evidence. No such evidence is claimed by this probe.
