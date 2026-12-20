import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

const BASE_URL = process.env.TRITONAI_BASE_URL?.trim() || "https://tritonai-api.ucsd.edu/v1";
const MODEL_HUB_URL = "https://tritonai-api.ucsd.edu/public/model_hub";
const FETCH_TIMEOUT_MS = 5000;
const MAX_OUTPUT_TOKENS = 32768;

type Cost = { input: number; output: number; cacheRead: number; cacheWrite: number };

type ModelDef = {
	id: string;
	name: string;
	reasoning: boolean;
	input: ("text" | "image")[];
	cost: Cost;
	thinkingLevelMap?: Record<string, string | null>;
	contextWindow: number;
	maxTokens: number;
};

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
};

const MIN_CONTEXT_TOKENS = 32768;

// pi prices are USD per million tokens; the hub reports USD per token.
const perMillion = (perToken: number | null | undefined) => Math.round((perToken ?? 0) * 1e6 * 1e6) / 1e6;

const DEEPSEEK_THINKING_LEVELS = {
	minimal: null,
	low: "low",
	medium: null,
	high: "high",
	xhigh: "xhigh",
	max: "max",
};

// Used when the public model hub cannot be reached at startup.
const FALLBACK_MODELS: ModelDef[] = [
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
		cost: { input: 0.15, output: 0.5, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 500000,
		maxTokens: MAX_OUTPUT_TOKENS,
	},
];

// api-heavy is a TritonAI alias that routes to DeepSeek.
const isDeepSeek = (id: string) => id.startsWith("api-deepseek") || id === "api-heavy";

async function fetchModels(): Promise<ModelDef[]> {
	const response = await fetch(MODEL_HUB_URL, { signal: AbortSignal.timeout(FETCH_TIMEOUT_MS) });
	if (!response.ok) throw new Error(`HTTP ${response.status}`);
	const hub = (await response.json()) as HubEntry[];
	const models: ModelDef[] = [];
	for (const m of hub) {
		if (!m.is_self_hosted || m.mode !== "chat" || !m.supports_function_calling) continue;
		if (!m.max_input_tokens || m.max_input_tokens < MIN_CONTEXT_TOKENS) continue;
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
			...(isDeepSeek(m.model_group) && { thinkingLevelMap: DEEPSEEK_THINKING_LEVELS }),
			contextWindow: m.max_input_tokens,
			maxTokens: Math.min(m.max_output_tokens ?? MAX_OUTPUT_TOKENS, MAX_OUTPUT_TOKENS),
		});
	}
	if (models.length === 0) throw new Error("no matching models");
	return models;
}

export default async function (pi: ExtensionAPI) {
	const models = await fetchModels().catch(() => FALLBACK_MODELS);
	pi.registerProvider("tritonai", {
		name: "UCSD TritonAI",
		baseUrl: BASE_URL,
		apiKey: "$TRITONAI_API_KEY",
		api: "openai-completions",
		models,
	});
}
