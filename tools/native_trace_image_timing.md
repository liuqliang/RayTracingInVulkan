# Full-resolution native TraceRay layout probe

Default-off shader types 32/33/34 extend the three-way comparison to independent pixel rays. This is a primary visibility/depth probe through the actual scene acceleration structures, not a material-shaded, multi-bounce path tracer.

- 32: instrumented divergent calls, including call clocks, boundary clock and SM/warp identities, stored to a separate diagnostic image.
- 33: same divergent call sites with diagnostic instructions removed.
- 34: explicit common call; identical hit/miss and output logic to 33.

All variants output `(hit_t, primitive_id+1, instance_id+1, 2)` for a hit and `(-1,0,0,1)` for a miss. The runner validates every pixel and requires matching SHA-256 of the entire RGBA32F result image across variants and repetitions. Instrumentation is isolated from that result image; instrumentation payload and extra diagnostic writes remain part of type 32's cost. Probe shaders do not shade materials or create child rays.

The default 1024x1024 launch has 1,048,576 invocations. `--bounces 1` generates pixel-center directions over the camera viewport, using the inverse projection and view matrices; `--bounces 0` traces the same center ray for all invocations as a scaling control. These are probe-only meanings of the existing argument. `--shadowrays 16` splits the initial subgroup lanes at 16. There are no clock or SM-identity instructions in the clean shaders.

## Reproduce

### Optional timestamp-granularity diagnostic (2026-09-24)

`RT_COHORT_TIMING_BATCH=16` records 256 timestamp pairs, each around 16
dispatches rather than one. Warmups are unchanged and the existing inter-dispatch
write/write memory barriers remain. The start-timestamp execution barrier occurs
once per batch, not once per dispatch. Thus this measures amortized batch cost,
not an identical latency experiment with a more precise clock: both timestamp
overhead and command-stream serialization can change. Divide `duration_ns` by
the explicit CSV `dispatch_count` only in a separate diagnostic analyzer.
Default/unset or `1` preserves the original one-pair-per-dispatch behavior;
other values fail. Normal timing readers reject batch rows; the scale runner
clears the diagnostic environment variable. Do not merge batch results into
the original sweep or call them pure RTcore latency.

The existing opt-in `RT_COHORT_NGFX_CAPTURE=1` delimiter now also covers image
probes. Capture/profiler runs must be separate from native timing runs. No shader
instrumentation is added by either host-side switch.

```sh
cmake -S . -B build/linux
cmake --build build/linux -j 12
python3 -m unittest discover -s tools -p 'test_native*py'
python3 tools/run_native_trace_image_timing.py --size 1024 --output-dir build/linux/image-probe-NEW
```

The default matrix is 3 scenes x 2 ray distributions x 3 variants x 3 repetitions = 54 processes. Variant order rotates across repetitions. Each process records 64 warmups and 256 measured dispatches using the existing external timestamp harness, then reads back only the final output outside the timing interval. This establishes final-output parity, not an individual hash for every intermediate dispatch. All repeated dispatches have identical deterministic inputs. Scene initialization, AS construction, image readback and compression are excluded from timing.

Raw result images are replaced by lossless `.rgba32f.gz` files after validation; no result data is discarded. Timing CSVs, logs, GPU telemetry and JSON summaries are retained. Each process refuses other compute jobs before and after rendering. This does not reserve the GPU; clocks remain dynamic. Nanoseconds per ray are a throughput-normalized value, not individual ray latency.

Comparison with the 32-ray probe must note that the full-resolution probe has a different output protocol. Interpret B/C within each experiment, not the absolute A/B instrumentation cost across experiments. Native driver machine-code merging cannot be inferred solely from timing or SPIR-V call counts.

## Same-ray scale control

`python3 tools/run_native_warp_scale.py --output-dir build/linux/warp-scale-NEW`
compares clean types 33/34 on Car with 1, 4, 16, 64, 256, 1024 and 32768
logical warps (32 invocations each), three process repeats, identical center
rays and identical output protocol throughout. Scale and variant order reverse
on the second repeat. This varies total work, **not controlled per-SM residency**.
The default is 8192 warmups followed by 256 measured dispatches; the native
timing harness accepts `RT_COHORT_WARMUPS=0..32768` and otherwise retains 64.

GPU clocks are sampled at a requested 20 ms interval. The logged host envelope
starts after command recording and ends after device idle, including warmups,
measured work and final output copy. Its clock statistics are not sample-exact
clocks for the final 256 dispatches, and are not used to convert timings into
cycles. Quarter medians detect within-run drift; repeat ranges expose
between-process variation. Dynamic clocks, rebuilt AS/pipelines and cache state
remain possible confounders. A shrinking layout gap supports but cannot prove
inter-warp latency hiding without corroborating scheduler/occupancy evidence.

### Dense 1–1024 follow-up (prepared; GPU execution pending)

Use `python3 tools/run_native_warp_scale.py --dense --output-dir build/linux/warp-scale-dense-NEW`.
The 22 points are 1, 2, 4, 8, 16, 24, 32, 64, 96, 128, 160, 192, 224,
256, 320, 384, 448, 512, 640, 768, 896 and 1024 logical warps. Three repeats
and two layouts give 132 processes and 33792 timed dispatches. Keep 8192
warmups, Car, same rays, 16/16 split, output and clock sampling unchanged.
All selected points at or above 32 warps keep image width 1024; smaller
points use one row. No invocation padding is used. Existing power-of-two
dimensions are unchanged. Custom integer counts are now supported too.

Report per-process medians and repeat ranges, paired B/C reductions, quarter
drift and clock ranges. Do not fit a staircase as a prior assumption: a
candidate knee must recur across repeats and exceed the observed repeat
variation; otherwise report an unresolved transition. Any apparent knee can
be followed by a bounded five-repeat local scan before claiming reproducibility.
Total rays and total logical warps increase together, so this sweep does not
separate ray-count effects from warp-count effects or measure per-SM occupancy.
Do not run while other compute processes are present, even at instantaneous
zero utilization; do not stop their jobs or change global clock settings.
