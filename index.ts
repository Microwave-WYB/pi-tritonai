import type { ExtensionAPI, ProviderModelConfig } from "@earendil-works/pi-coding-agent";

type ChatModelConfig = Extract<ProviderModelConfig, { type?: "chat" }>;

const DEFAULT_BASE_URL = "https://tritonai-api.ucsd.edu/v1";
const MODEL_HUB_URL = "https://tritonai-api.ucsd.edu/public/model_hub";
const FETCH_TIMEOUT_MS = 5000;
const MAX_OUTPUT_TOKENS = 32768;
const MIN_CONTEXT_TOKENS = 32768;

type HubEntry = {
	model_group: string;
	mode?: string;
	is_self_hosted?: boolean;
	max_input_tokens?: number | null;
	max_output_tokens?: number | null;
	supports_vision?: boolean;
	supports_reasoning?: boolean;
	supports_function_calling?: boolean;
	input_cost_per_token?: number | null;
	output_cost_per_token?: number | null;
	deployment_pricing?: { costs?: { cache_read_input_token_cost?: number | null } }[] | null;
	custom_metadata?: { real_model_name?: string | null } | null;
};

// pi prices are USD per million tokens; the hub reports USD per token.
const perMillion = (perToken: number | null | undefined) => Math.round((perToken ?? 0) * 1e6 * 1e6) / 1e6;

const DEEPSEEK_THINKING_LEVELS: ChatModelConfig["thinkingLevelMap"] = {
	off: "none",
	minimal: null,
	low: "low",
	medium: null,
	high: "high",
	xhigh: "xhigh",
	max: "max",
};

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

// Match DeepSeek model groups and aliases (e.g. api-heavy) from hub metadata rather than hardcoding aliases.
const isDeepSeek = (m: HubEntry) =>
	m.model_group.startsWith("api-deepseek") ||
	m.custom_metadata?.real_model_name?.toLowerCase().includes("deepseek") === true;

async function fetchModels(): Promise<ChatModelConfig[]> {
	const response = await fetch(MODEL_HUB_URL, { signal: AbortSignal.timeout(FETCH_TIMEOUT_MS) });
	if (!response.ok) throw new Error(`HTTP ${response.status}`);
	const hub = (await response.json()) as unknown;
	if (!Array.isArray(hub)) throw new Error("unexpected model hub response");
	const models: ChatModelConfig[] = [];
	for (const m of hub as HubEntry[]) {
		if (!m.model_group || !m.is_self_hosted || m.mode !== "chat" || !m.supports_function_calling) continue;
		if (!m.max_input_tokens || m.max_input_tokens < MIN_CONTEXT_TOKENS) continue;
		const maxOutput = m.max_output_tokens && m.max_output_tokens > 0 ? m.max_output_tokens : MAX_OUTPUT_TOKENS;
		models.push({
			id: m.model_group,
			name: m.model_group,
			reasoning: m.supports_reasoning === true,
			input: m.supports_vision ? ["text", "image"] : ["text"],
			cost: {
				input: perMillion(m.input_cost_per_token),
				output: perMillion(m.output_cost_per_token),
				cacheRead: perMillion(m.deployment_pricing?.[0]?.costs?.cache_read_input_token_cost),
				cacheWrite: 0,
			},
			...(isDeepSeek(m) && { thinkingLevelMap: DEEPSEEK_THINKING_LEVELS }),
			contextWindow: m.max_input_tokens,
			maxTokens: Math.min(maxOutput, MAX_OUTPUT_TOKENS),
		});
	}
	if (models.length === 0) throw new Error("no matching models");
	return models;
}

export default async function (pi: ExtensionAPI) {
	const baseUrl = resolveBaseUrl(process.env.TRITONAI_BASE_URL);
	const models = await fetchModels().catch(() => FALLBACK_MODELS);
	pi.registerProvider("tritonai", {
		name: "UCSD TritonAI",
		baseUrl,
		apiKey: "$TRITONAI_API_KEY",
		api: "openai-completions",
		models,
	});
}
