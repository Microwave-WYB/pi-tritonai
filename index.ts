import type { ExtensionAPI, ProviderModelConfig } from "@earendil-works/pi-coding-agent";

type ChatModelConfig = Extract<ProviderModelConfig, { type?: "chat" }>;

const DEFAULT_BASE_URL = "https://tritonai-api.ucsd.edu/v1";
const MODEL_HUB_URL = "https://tritonai-api.ucsd.edu/public/model_hub";
const FETCH_TIMEOUT_MS = 5000;
const MAX_OUTPUT_TOKENS = 32768;
const MIN_CONTEXT_TOKENS = 32768;

type ThinkingLevelMap = NonNullable<ChatModelConfig["thinkingLevelMap"]>;
type Reasoning = Pick<ChatModelConfig, "reasoning" | "thinkingLevelMap">;

// The fields of a usable hub entry, after type checks.
type HubModel = {
	id: string;
	contextWindow: number;
	maxOutputTokens: number | undefined;
	vision: boolean;
	reasoning: boolean;
	declaredEfforts: string[];
	inputCost: number | undefined;
	outputCost: number | undefined;
	cacheReadCost: number | undefined;
};

type ParsedEntry = { kind: "model"; model: HubModel } | { kind: "unsupported" } | { kind: "malformed" };

// pi prices are USD per million tokens; the hub reports USD per token.
const perMillion = (perToken: number | undefined) => Math.round((perToken ?? 0) * 1e6 * 1e6) / 1e6;

// Thinking levels: a string is the reasoning_effort to send, null hides the level in pi. pi offers off to high
// unless they are null, and xhigh and max only when they are mapped.

// The gateway rejects minimal and medium with HTTP 400. "none" turns thinking off.
const DEEPSEEK_THINKING_LEVELS: ThinkingLevelMap = {
	off: "none",
	minimal: null,
	low: "low",
	medium: null,
	high: "high",
	xhigh: "xhigh",
	max: "max",
};

// The gateway rejects none, minimal and max with HTTP 400.
const MUSE_THINKING_LEVELS: ThinkingLevelMap = {
	off: null,
	minimal: null,
	low: "low",
	medium: "medium",
	high: "high",
	xhigh: "xhigh",
	max: null,
};

// The hub declares these efforts for GLM 5.3 Flash on its api-default alias, but not on the model itself.
const GLM_THINKING_LEVELS = declaredThinkingLevels(["low", "high", "max"]);

// Everything else keeps thinking whether reasoning_effort is "none" or left out, so pi must not offer off.
const ALWAYS_THINKING_LEVELS: ThinkingLevelMap = { off: null };

function declaredThinkingLevels(efforts: string[]): ThinkingLevelMap {
	const effort = (value: string) => (efforts.includes(value) ? value : null);
	return {
		off: effort("none"),
		minimal: effort("minimal"),
		low: effort("low"),
		medium: effort("medium"),
		high: effort("high"),
		xhigh: effort("xhigh"),
		max: effort("max"),
	};
}

function reasoningFor(m: HubModel): Reasoning {
	// The hub marks instant variants as reasoning models, but they never think at any effort.
	if (!m.reasoning || m.id.endsWith("-instant")) return { reasoning: false };
	return { reasoning: true, thinkingLevelMap: thinkingLevelsFor(m) };
}

function thinkingLevelsFor(m: HubModel): ThinkingLevelMap {
	if (m.id.startsWith("api-deepseek")) return DEEPSEEK_THINKING_LEVELS;
	if (m.id.includes("muse-glimmer")) return MUSE_THINKING_LEVELS;
	if (m.id.startsWith("api-glm")) return GLM_THINKING_LEVELS;
	if (m.declaredEfforts.length > 0) return declaredThinkingLevels(m.declaredEfforts);
	return ALWAYS_THINKING_LEVELS;
}

// Used when the public model hub cannot be reached at startup.
const FALLBACK_MODELS: ChatModelConfig[] = [
	{
		id: "api-deepseek-4.1-flash",
		name: "api-deepseek-4.1-flash",
		reasoning: true,
		input: ["text", "image"],
		cost: { input: 0.25, output: 0.75, cacheRead: 0.02, cacheWrite: 0 },
		thinkingLevelMap: DEEPSEEK_THINKING_LEVELS,
		contextWindow: 524288,
		maxTokens: MAX_OUTPUT_TOKENS,
	},
	{
		id: "api-glm-5.3-flash",
		name: "api-glm-5.3-flash",
		reasoning: true,
		input: ["text", "image"],
		cost: { input: 0.15, output: 0.5, cacheRead: 0.04, cacheWrite: 0 },
		thinkingLevelMap: GLM_THINKING_LEVELS,
		contextWindow: 500000,
		maxTokens: MAX_OUTPUT_TOKENS,
	},
];

function resolveBaseUrl(raw: string | undefined): string {
	const trimmed = raw?.trim();
	if (!trimmed) return DEFAULT_BASE_URL;
	let url: URL;
	try {
		url = new URL(trimmed);
	} catch {
		throw new Error("Invalid TRITONAI_BASE_URL: expected an http(s) URL");
	}
	if (url.protocol !== "http:" && url.protocol !== "https:") {
		throw new Error(`Invalid TRITONAI_BASE_URL: unsupported protocol "${url.protocol}"`);
	}
	return trimmed.replace(/\/+$/, "");
}

const isRecord = (value: unknown): value is Record<string, unknown> =>
	typeof value === "object" && value !== null && !Array.isArray(value);
const isOptionalNumber = (value: unknown): value is number | null | undefined =>
	value === undefined || value === null || (typeof value === "number" && Number.isFinite(value));
const isOptionalStringArray = (value: unknown): value is string[] | null | undefined =>
	value === undefined || value === null || (Array.isArray(value) && value.every((v) => typeof v === "string"));

function cacheReadCostOf(entry: Record<string, unknown>): unknown {
	const pricing = Array.isArray(entry.deployment_pricing) ? (entry.deployment_pricing[0] as unknown) : undefined;
	const costs = isRecord(pricing) ? pricing.costs : undefined;
	return isRecord(costs) ? costs.cache_read_input_token_cost : undefined;
}

function parseHubEntry(entry: unknown): ParsedEntry {
	if (!isRecord(entry)) return { kind: "malformed" };
	if (entry.is_self_hosted !== true || entry.mode !== "chat" || entry.supports_function_calling !== true) {
		return { kind: "unsupported" };
	}
	const {
		model_group: id,
		max_input_tokens: contextWindow,
		max_output_tokens: maxOutputTokens,
		input_cost_per_token: inputCost,
		output_cost_per_token: outputCost,
		supported_reasoning_efforts: declaredEfforts,
	} = entry;
	const cacheReadCost = cacheReadCostOf(entry);
	if (
		typeof id !== "string" ||
		id === "" ||
		!isOptionalNumber(contextWindow) ||
		!isOptionalNumber(maxOutputTokens) ||
		!isOptionalNumber(inputCost) ||
		!isOptionalNumber(outputCost) ||
		!isOptionalNumber(cacheReadCost) ||
		!isOptionalStringArray(declaredEfforts)
	) {
		return { kind: "malformed" };
	}
	if (!contextWindow || contextWindow < MIN_CONTEXT_TOKENS) return { kind: "unsupported" };
	return {
		kind: "model",
		model: {
			id,
			contextWindow,
			maxOutputTokens: maxOutputTokens ?? undefined,
			vision: entry.supports_vision === true,
			reasoning: entry.supports_reasoning === true,
			declaredEfforts: declaredEfforts ?? [],
			inputCost: inputCost ?? undefined,
			outputCost: outputCost ?? undefined,
			cacheReadCost: cacheReadCost ?? undefined,
		},
	};
}

function toModelConfig(m: HubModel): ChatModelConfig {
	const maxOutput = m.maxOutputTokens && m.maxOutputTokens > 0 ? m.maxOutputTokens : MAX_OUTPUT_TOKENS;
	return {
		id: m.id,
		name: m.id,
		...reasoningFor(m),
		input: m.vision ? ["text", "image"] : ["text"],
		cost: {
			input: perMillion(m.inputCost),
			output: perMillion(m.outputCost),
			cacheRead: perMillion(m.cacheReadCost),
			cacheWrite: 0,
		},
		contextWindow: m.contextWindow,
		maxTokens: Math.min(maxOutput, MAX_OUTPUT_TOKENS),
	};
}

// Goes to stderr so that it also shows with --print and --list-models.
const warn = (message: string) => console.error(`[pi-tritonai] ${message}`);
const reasonOf = (error: unknown) => (error instanceof Error ? error.message : String(error));

// Errors carry fixed messages: fetch can quote an invalid Authorization header, and with it the key.
async function fetchJson(url: string, headers: Record<string, string> = {}): Promise<unknown> {
	const response = await fetch(url, { headers, signal: AbortSignal.timeout(FETCH_TIMEOUT_MS) }).catch(
		(error: unknown) => {
			throw new Error(error instanceof Error && error.name === "TimeoutError" ? "timed out" : "request failed");
		},
	);
	if (!response.ok) throw new Error(`HTTP ${response.status}`);
	return response.json().catch(() => {
		throw new Error("invalid JSON");
	});
}

async function fetchHubModels(): Promise<ChatModelConfig[]> {
	const hub = await fetchJson(MODEL_HUB_URL);
	if (!Array.isArray(hub)) throw new Error("unexpected response");
	const entries = hub.map(parseHubEntry);
	const models = entries.flatMap((entry) => (entry.kind === "model" ? [toModelConfig(entry.model)] : []));
	if (models.length === 0) throw new Error("no matching models");
	const malformed = entries.filter((entry) => entry.kind === "malformed").length;
	if (malformed > 0) warn(`Skipped malformed model hub entries: ${malformed}.`);
	return models;
}

// The hub is public and also lists models that a key's team cannot call. The gateway's /models lists what it can.
async function fetchAccessibleIds(baseUrl: string, apiKey: string): Promise<Set<string>> {
	const body = await fetchJson(`${baseUrl}/models`, { Authorization: `Bearer ${apiKey}` });
	if (!isRecord(body) || !Array.isArray(body.data)) throw new Error("unexpected response");
	return new Set(body.data.flatMap((m: unknown) => (isRecord(m) && typeof m.id === "string" ? [m.id] : [])));
}

async function discoverModels(baseUrl: string, apiKey: string | undefined): Promise<ChatModelConfig[]> {
	const [models, accessibleIds] = await Promise.all([
		fetchHubModels().catch((error: unknown) => {
			warn(`Could not load the model hub (${reasonOf(error)}). Using the built-in model list.`);
			return FALLBACK_MODELS;
		}),
		apiKey
			? fetchAccessibleIds(baseUrl, apiKey).catch((error: unknown) => {
					warn(`Could not check which models your key can use (${reasonOf(error)}). Showing all models.`);
					return undefined;
				})
			: undefined,
	]);
	if (!accessibleIds) return models;
	const accessible = models.filter((m) => accessibleIds.has(m.id));
	if (accessible.length > 0) return accessible;
	warn("Your key's model list has none of the known models. Showing all models.");
	return models;
}

export default async function (pi: ExtensionAPI) {
	const baseUrl = resolveBaseUrl(process.env.TRITONAI_BASE_URL);
	const models = await discoverModels(baseUrl, process.env.TRITONAI_API_KEY?.trim());
	pi.registerProvider("tritonai", {
		name: "UCSD TritonAI",
		baseUrl,
		apiKey: "$TRITONAI_API_KEY",
		api: "openai-completions",
		models,
	});
}
