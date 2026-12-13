# Backend inference integration

This is the private model-provider contract for the NestJS backend described in the
architecture implementation specifications. NestJS owns public APIs, authentication,
consent, turn jobs, safety workflow, catalogue eligibility, persistence, and user
approval. This Python service owns the AfriqueQwen model process and constrained
inference only.

## Request flow

1. The authenticated backend saves the user message and enqueues an idempotent turn.
2. Its worker builds the minimum necessary, user-scoped context and applies the current
   backend safety/consent rules.
3. The worker calls `POST /internal/v1/generate` with a versioned task prompt, JSON input,
   and the expected output schema.
4. The worker validates the returned object against its own strict schema and current
   domain state. It rejects stale consent, safety, catalogue, session, or version data.
5. Backend domain services persist accepted results and emit events. The frontend polls
   the backend turn endpoint; it never calls this model endpoint.

The private endpoint is excluded from the public OpenAPI document. It is disabled until
`MWIZERWA_INTERNAL_API_KEY` is configured and requires that value in the
`X-Internal-API-Key` header. Keep the service on a private network, rotate the secret,
and do not put it in a browser or application bundle. `/health` remains a readiness
endpoint, not an authorization mechanism.

## Contract

```http
POST /internal/v1/generate
Content-Type: application/json
X-Internal-API-Key: <server-only-secret>
```

```json
{
  "request_id": "opaque-turn-task-uuid",
  "schema_version": "reply.v1",
  "task": "conversation_reply",
  "system": "Versioned trusted task instructions and policy boundaries.",
  "input": {
    "locale": "en",
    "current_message": "I am worried about starting my schoolwork.",
    "confirmed_goal": "Feel more able to start tasks",
    "eligible_equipment": ["THOUGHT_DETECTOR"]
  },
  "schema": {
    "type": "object",
    "properties": {
      "reply": {"type": "string"},
      "nextAction": {"type": "string", "enum": ["ask", "offer_activity", "none"]},
      "equipmentCode": {"type": ["string", "null"]}
    },
    "required": ["reply", "nextAction", "equipmentCode"],
    "additionalProperties": false
  },
  "max_output_tokens": 384,
  "temperature": 0.3
}
```

Success (`200`):

```json
{
  "request_id": "opaque-turn-task-uuid",
  "schema_version": "reply.v1",
  "output": {
    "reply": "Starting can feel difficult when you are worried about failing. What would make the first step feel manageable?",
    "nextAction": "ask",
    "equipmentCode": null
  },
  "model": "AfriqueQwen3.5-4B-Instruct-v1.i1-Q4_K_M",
  "latency_ms": 42100,
  "usage": {"prompt_tokens": 910, "completion_tokens": 49}
}
```

The example timings and content are illustrative. The model is constrained to JSON, but
schema validity, source-message ownership, candidate IDs, consent, safety state, and
version consistency remain backend validation responsibilities. The provider never
persists a proposal or claims an action was completed.

### Bounds and errors

| Status | Meaning | Backend handling |
|---|---|---|
| `200` | Structured output generated | Validate schema and current domain state before commit |
| `401` | Missing or incorrect internal credential | Treat as configuration/security failure; do not retry blindly |
| `422` | Invalid or oversized request | Fix the task payload; do not retry unchanged |
| `502` | Model error, malformed JSON, or output limit reached | Keep the user message; use the backend's reviewed fallback/retry policy |
| `503` | Model not ready or private endpoint disabled | Back off and report provider unavailable |

Request bounds are 64 KiB total, 20,000 characters for `system`, 80 for `task`, 32 to
768 output tokens, and temperature 0 to 1. Unknown request fields are rejected. The
service does not log request input or model output. It echoes `request_id` and
`schema_version` for the backend's audit record.

## Performance and queue behavior

Call the inference service from the existing backend worker, not inside a latency-bound
public request. The local CPU benchmark at six threads recorded about 50 seconds median
to first token and 73 seconds median total for its short structured prompts; it used two
trials per thread count and is a planning signal, not a production percentile. The
backend's illustrative 15-second provider timeout is too short for this CPU deployment.

Start with worker concurrency **one per model process**, a client request deadline of at
least 180 seconds, and a larger overall turn deadline that includes safety checks and
validation. Confirm p95 under the actual deployment load before launch. Keep retries
bounded; a client timeout does not safely cancel an in-progress llama.cpp generation.
Do not automatically launch a duplicate inference after an ambiguous timeout. Deduplicate
turn jobs in the backend by event/task ID and reuse the same request ID for tracing.

The current model uses one serialized llama.cpp context. Running multiple API worker
processes loads another copy of the model and increases memory use; do not scale this
service horizontally on a memory-limited host without measuring RAM first.

## Configuration

Set these values on the AI host:

```text
MWIZERWA_INTERNAL_API_KEY=<long random server-only secret>
MWIZERWA_API_MODE=provider
MWIZERWA_LLM_N_THREADS=6
MWIZERWA_API_HOST=127.0.0.1
MWIZERWA_API_PORT=8000
```

For separate containers/hosts, bind only to a private interface/network and apply the
same secret through the platform's secret manager. The default bind is loopback.
`MWIZERWA_API_MODE=provider` disables `/chat`, `/voice`, audio routes, interactive docs,
and public OpenAPI for the backend deployment. The default `standalone` mode keeps those
routes available for current local workflows. They are not the backend's provider
contract and must not be exposed as the product's authenticated public API.

The backend's `AI_BASE_URL` should point to this private service. Keep `AI_API_KEY` in
the backend secret store and map it to `X-Internal-API-Key`; do not forward an end-user
token as the provider credential.

## NestJS adapter sketch

The backend owns its `ModelProvider` interface and validates the output with the task's
Zod schema. The adapter maps that interface to this endpoint:

```ts
async function generate<T>(req: ProviderRequest<T>): Promise<ProviderResult<T>> {
  const response = await fetch(`${AI_BASE_URL}/internal/v1/generate`, {
    method: "POST",
    headers: {
      "content-type": "application/json",
      "x-internal-api-key": AI_API_KEY,
    },
    signal: AbortSignal.timeout(req.timeoutMs),
    body: JSON.stringify({
      request_id: req.requestId,
      schema_version: req.schemaVersion,
      task: req.task,
      system: req.system,
      input: req.input,
      schema: req.schema,
      max_output_tokens: req.maxOutputTokens,
    }),
  });

  if (!response.ok) throw new ProviderUnavailableError(response.status);
  const result = await response.json();
  const parsed = req.outputValidator.safeParse(result.output);
  if (!parsed.success) throw new ProviderSchemaError();
  return {
    output: parsed.data,
    model: result.model,
    latencyMs: result.latency_ms,
    usage: result.usage,
  };
}
```

The adapter sketch is not included in this Python repository because the NestJS backend
code is maintained separately. `temperature` is optional and defaults to `0.2`; pass it
only when the task has an evaluated reason to override that default. Keep the request
ID stable across worker retries for tracing, while the backend job/outbox remains the
authoritative idempotency mechanism.

## Scope boundary

This endpoint does not implement the NestJS queue, public `/api/v1` routes, conversation
or house persistence, user identity, consent records, catalogue lookup, room/session
state, progress analytics, notifications, or crisis dispatch. It also does not make the
current standalone `/chat` engine a house planner. Backend prompts may request claims,
reply text, or bounded proposals, but the backend must validate and own those proposals.

The current standalone conversation engine and its safety/exercise behavior are retained
for existing local workflows. This provider endpoint shares the same model instance and
inference lock without sharing standalone conversation history or exercise state.
