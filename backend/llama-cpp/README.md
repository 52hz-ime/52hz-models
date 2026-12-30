# Cached raw Token probabilities

This patch applies to llama.cpp commit 44d50873b56b568c28ef2ad8d6445069feaa9fbd, build b12648. It adds an opt-in raw_scores mode to the native /completion endpoint. Build the image from this directory.

~~~sh
docker build -t 52hz-llama-score backend/llama-cpp
make serve MODEL=27b WORKERS=1 PORT=8092 IMAGE=52hz-llama-score
~~~

For an already running model service, release its GPU memory before loading another copy of the 27B model. The regular make serve command uses the same model and runtime options as the original service.

## Request

~~~json
{
  "prompt": [248045, 8678],
  "n_predict": 1,
  "n_probs": 2048,
  "raw_scores": true,
  "score_ids": [18, 96220],
  "cache_prompt": true,
  "samplers": [],
  "post_sampling_probs": false
}
~~~

The response contains completion_probabilities with an EOS entry, top_logprobs, and selected_logprobs. Each requested item includes its Token ID, original bytes, and logprob. The normalizer covers the complete vocabulary. UTF-8 byte fragments are supported. The request returns probabilities after prompt evaluation and releases the slot.

The model thread owns a bounded FIFO cache keyed by the complete text Token prefix. It holds up to 128 entries and approximately 128 MiB of FP32 log probabilities. A later request with the same prefix can use n_probs=0 to retrieve additional score_ids. score_cache_hit reports reuse. Model teardown and adapter changes invalidate the cache. The initial implementation accepts text-only native requests with one result, no adapters, at most 16384 Top-k entries and 4096 selected IDs.

The Dockerfile builds the patched server against the pinned source and copies its binaries into the pinned CUDA runtime image. It reuses that image's CUDA backend library.

## Decoder

Append --raw-scores to experiments/v2_probe.py. The flag selects this endpoint mode explicitly. trace.forward_calls counts actual probability HTTP requests, trace.model_evaluations counts cache misses, and trace.score_units retains the legacy budget accounting of one unit per distribution or selected Token. This makes the fixed-budget regression comparable with earlier runs.

The performance experiments and regression reports are recorded in the docs repository under iter-10-v2-performance-optimization.md.
