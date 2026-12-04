"""OTel metric instrument singletons shared across api, worker, and retrieval/generation code."""

from opentelemetry import metrics

meter = metrics.get_meter("ask_the_docs")

LLM_LATENCY_BUCKETS = (0.5, 1, 2.5, 5, 10, 20, 30, 60, 90, 120)
# prometheus_client's own default histogram buckets -- OTel SDK's default
# (0, 5, 10, 25...) is too coarse for sub-5s retrieval/rerank latencies.
DEFAULT_LATENCY_BUCKETS = (
    0.005,
    0.01,
    0.025,
    0.05,
    0.075,
    0.1,
    0.25,
    0.5,
    0.75,
    1.0,
    2.5,
    5.0,
    7.5,
    10.0,
)

cache_result_total = meter.create_counter(
    "cache_result", description="Answer cache lookups by outcome"
)
citation_guardrail_total = meter.create_counter(
    "citation_guardrail", description="Citation guardrail checks by outcome"
)
refusal_total = meter.create_counter(
    "refusal", description="Answers refused by the pipeline"
)
route_total = meter.create_counter(
    "route", description="Routing decisions by intent and source"
)

route_latency_seconds = meter.create_histogram(
    "route_latency",
    unit="s",
    description="Routing/query-rewrite LLM call latency",
    explicit_bucket_boundaries_advisory=LLM_LATENCY_BUCKETS,
)
retrieve_latency_seconds = meter.create_histogram(
    "retrieve_latency",
    unit="s",
    description="Hybrid retrieval latency",
    explicit_bucket_boundaries_advisory=DEFAULT_LATENCY_BUCKETS,
)
rerank_latency_seconds = meter.create_histogram(
    "rerank_latency",
    unit="s",
    description="Reranking latency",
    explicit_bucket_boundaries_advisory=DEFAULT_LATENCY_BUCKETS,
)
generate_latency_seconds = meter.create_histogram(
    "generate_latency",
    unit="s",
    description="LLM generation latency",
    explicit_bucket_boundaries_advisory=LLM_LATENCY_BUCKETS,
)

gen_ai_client_inference_duration = meter.create_histogram(
    "gen_ai.client.inference.duration",
    unit="s",
    description="Duration of GenAI client inference operations",
    explicit_bucket_boundaries_advisory=LLM_LATENCY_BUCKETS,
)
gen_ai_client_inference_usage_input_tokens = meter.create_counter(
    "gen_ai.client.inference.usage.input_tokens",
    unit="{token}",
    description="Input tokens used per GenAI client inference operation",
)
gen_ai_client_inference_usage_output_tokens = meter.create_counter(
    "gen_ai.client.inference.usage.output_tokens",
    unit="{token}",
    description="Output tokens used per GenAI client inference operation",
)
gen_ai_client_inference_usage_cache_read_input_tokens = meter.create_counter(
    "gen_ai.client.inference.usage.cache_read.input_tokens",
    unit="{token}",
    description="Input tokens served from the provider's prompt cache",
)
gen_ai_client_inference_usage_cache_write_input_tokens = meter.create_counter(
    "gen_ai.client.inference.usage.cache_write.input_tokens",
    unit="{token}",
    description="Input tokens written to the provider's prompt cache",
)

ingest_job_total = meter.create_counter(
    "ingest_job", description="Ingestion jobs processed by the worker, by outcome"
)
build_index_latency_seconds = meter.create_histogram(
    "build_index_latency",
    unit="s",
    description="Index build latency per ingestion job",
    explicit_bucket_boundaries_advisory=(1, 5, 10, 30, 60, 120, 300, 600),
)
job_queue_depth = meter.create_gauge(
    "job_queue_depth", description="Pending jobs in the NATS JetStream consumer"
)
worker_job_latency_seconds = meter.create_histogram(
    "worker_job_latency",
    unit="s",
    description="Time from job enqueue to completion",
    explicit_bucket_boundaries_advisory=(1, 5, 10, 30, 60, 120, 300, 600, 900, 1800),
)


def record_token_usage(span, attrs: dict, usage) -> None:
    """Records one LLM call's token counts; usage is a result object, or None when the call produced none."""
    cache_read = getattr(usage, "cache_read_input_tokens", None)
    cache_write = getattr(usage, "cache_creation_input_tokens", None)
    input_tokens = getattr(usage, "input_tokens", None)
    if input_tokens is not None:
        # The convention's input count includes cached tokens, which Anthropic reports separately.
        input_tokens += (cache_read or 0) + (cache_write or 0)
    for suffix, value, counter in (
        ("input_tokens", input_tokens, gen_ai_client_inference_usage_input_tokens),
        ("output_tokens", getattr(usage, "output_tokens", None), gen_ai_client_inference_usage_output_tokens),
        ("cache_read.input_tokens", cache_read or None, gen_ai_client_inference_usage_cache_read_input_tokens),
        ("cache_write.input_tokens", cache_write or None, gen_ai_client_inference_usage_cache_write_input_tokens),
    ):
        if value is not None:
            span.set_attribute(f"gen_ai.usage.{suffix}", value)
            counter.add(value, {**attrs, "gen_ai.token.modality": "text"})
