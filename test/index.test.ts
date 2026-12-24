import assert from "node:assert/strict";
import { afterEach, beforeEach, mock, test } from "node:test";
import type { Model as PiModel } from "@earendil-works/pi-ai";
import { clampThinkingLevel, getSupportedThinkingLevels } from "@earendil-works/pi-ai/models";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import extension from "../index.ts";

const HUB_URL = "https://tritonai-api.ucsd.edu/public/model_hub";
const MODELS_URL = "https://tritonai-api.ucsd.edu/v1/models";
const FALLBACK_IDS = ["api-deepseek-4.1-flash", "api-glm-5.3-flash"];

type Provider = Parameters<ExtensionAPI["registerProvider"]>[1];
type Model = PiModel<"openai-completions">;
type Reply = () => Response | Promise<Response>;

// Trimmed copies of real model hub entries.
const entry = (model_group: string, overrides: Record<string, unknown> = {}) => ({
	model_group,
	mode: "chat",
	is_self_hosted: true,
	max_input_tokens: 262144,
	max_output_tokens: 262144,
	supports_vision: true,
	supports_reasoning: true,
	supports_function_calling: true,
	supported_reasoning_efforts: null,
	input_cost_per_token: 1.0000000000000001e-7,
	output_cost_per_token: 3e-7,
	deployment_pricing: null,
	custom_metadata: null,
	...overrides,
});

const deepseek = entry("api-deepseek-4.1-flash", {
	max_input_tokens: 524288,
	max_output_tokens: 524288,
	input_cost_per_token: 2.5e-7,
	output_cost_per_token: 7.5e-7,
	deployment_pricing: [{ costs: { cache_read_input_token_cost: 2e-8 } }],
});
const heavy = entry("api-heavy", {
	supported_reasoning_efforts: ["low", "high", "max"],
	custom_metadata: { real_model_name: "DeepSeek 4.1 Flash" },
});
const glm = entry("api-glm-5.3-flash");
const defaultAlias = entry("api-default", { supported_reasoning_efforts: ["low", "high", "max"] });
const muse = entry("api-muse-glimmer-30b");
const onyxMuse = entry("onyx-muse-glimmer-30b", { input_cost_per_token: null, output_cost_per_token: null });
const inkling = entry("api-inkling-2-mini");
const inklingInstant = entry("onyx-inkling-2-mini-instant");
const hub = [deepseek, heavy, glm, defaultAlias, muse, onyxMuse, inkling, inklingInstant];

const json = (body: unknown, status = 200): Reply => () => new Response(JSON.stringify(body), { status });
const accessTo = (...ids: string[]) => json({ object: "list", data: ids.map((id) => ({ id, object: "model" })) });

let warnings: string[];
let requests: { url: string; authorization: string | null }[];

beforeEach(() => {
	warnings = [];
	requests = [];
	delete process.env.TRITONAI_API_KEY;
	delete process.env.TRITONAI_BASE_URL;
	mock.method(console, "error", (message: string) => warnings.push(message));
});
afterEach(() => mock.restoreAll());

async function load(replies: Record<string, Reply>): Promise<{ provider: Provider; models: Model[] }> {
	mock.method(globalThis, "fetch", async (input: string | URL | Request, init?: RequestInit) => {
		const request = new Request(input, init);
		requests.push({ url: request.url, authorization: request.headers.get("authorization") });
		const reply = replies[request.url];
		assert.ok(reply, `unexpected request to ${request.url}`);
		return reply();
	});
	let provider: Provider | undefined;
	await extension({
		registerProvider: (name: string, config: Provider) => {
			assert.equal(name, "tritonai");
			provider = config;
		},
	} as unknown as ExtensionAPI);
	assert.ok(provider?.models);
	return { provider, models: provider.models as unknown as Model[] };
}

const ids = (models: Model[]) => models.map((m) => m.id);
const find = (models: Model[], id: string) => {
	const model = models.find((m) => m.id === id);
	assert.ok(model, `${id} is not registered`);
	return model;
};

test("pi offers only the thinking levels that work for each model family", async () => {
	const { models } = await load({ [HUB_URL]: json(hub) });
	const levels = Object.fromEntries(ids(models).map((id) => [id, getSupportedThinkingLevels(find(models, id))]));
	assert.deepEqual(levels, {
		"api-deepseek-4.1-flash": ["off", "low", "high", "xhigh", "max"],
		"api-heavy": ["low", "high", "max"],
		"api-glm-5.3-flash": ["low", "high", "max"],
		"api-default": ["low", "high", "max"],
		"api-muse-glimmer-30b": ["low", "medium", "high", "xhigh"],
		"onyx-muse-glimmer-30b": ["low", "medium", "high", "xhigh"],
		"api-inkling-2-mini": ["minimal", "low", "medium", "high"],
		// pi reports "off" as the only level of a model without reasoning.
		"onyx-inkling-2-mini-instant": ["off"],
	});
});

test("levels a model lacks move to one that it accepts", async () => {
	const { models } = await load({ [HUB_URL]: json(hub) });
	assert.equal(clampThinkingLevel(find(models, "api-heavy"), "off"), "low");
	assert.equal(clampThinkingLevel(find(models, "api-heavy"), "medium"), "high");
	assert.equal(clampThinkingLevel(find(models, "api-muse-glimmer-30b"), "minimal"), "low");
	assert.equal(clampThinkingLevel(find(models, "api-muse-glimmer-30b"), "max"), "xhigh");
});

test("only direct DeepSeek models send an effort for off", async () => {
	const { models } = await load({ [HUB_URL]: json(hub) });
	assert.equal(find(models, "api-deepseek-4.1-flash").thinkingLevelMap?.off, "none");
	const others = models.filter((m) => m.id !== "api-deepseek-4.1-flash" && m.reasoning);
	assert.deepEqual([...new Set(others.map((m) => m.thinkingLevelMap?.off))], [null]);
});

test("an alias without declared efforts still hides off", async () => {
	for (const supported_reasoning_efforts of [null, []]) {
		const { models } = await load({ [HUB_URL]: json([{ ...heavy, supported_reasoning_efforts }]) });
		assert.deepEqual(getSupportedThinkingLevels(find(models, "api-heavy")), ["minimal", "low", "medium", "high"]);
	}
});

test("converts hub prices and limits and leaves out unsuitable models", async () => {
	const { models } = await load({
		[HUB_URL]: json([
			deepseek,
			entry("small-output", { max_output_tokens: 8192, supports_vision: false, supports_reasoning: false }),
			onyxMuse,
			entry("gpt-6-sol", { is_self_hosted: false }),
			entry("api-tgpt-embeddings", { mode: "embedding" }),
			entry("onyx-gemma-4", { supports_function_calling: false }),
			entry("api-lightonocr-1b", { max_input_tokens: 8192 }),
			entry("no-context", { max_input_tokens: null }),
		]),
	});
	assert.deepEqual(ids(models), ["api-deepseek-4.1-flash", "small-output", "onyx-muse-glimmer-30b"]);
	const [direct, small, free] = models;
	assert.deepEqual(direct?.cost, { input: 0.25, output: 0.75, cacheRead: 0.02, cacheWrite: 0 });
	assert.deepEqual(direct?.input, ["text", "image"]);
	assert.equal(direct?.contextWindow, 524288);
	assert.equal(direct?.maxTokens, 32768);
	assert.deepEqual(small?.input, ["text"]);
	assert.equal(small?.maxTokens, 8192);
	assert.equal(small?.reasoning, false);
	assert.deepEqual(free?.cost, { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 });
	assert.deepEqual(warnings, []);
});

test("skips malformed hub entries and keeps the rest", async () => {
	const malformed = [
		null,
		"text",
		[],
		entry("numeric-id", { model_group: 5 }),
		entry("no-id", { model_group: undefined }),
		entry("string-context", { max_input_tokens: "524288" }),
		entry("string-output", { max_output_tokens: "8192" }),
		entry("string-price", { input_cost_per_token: "abc" }),
		entry("string-cache-price", { deployment_pricing: [{ costs: { cache_read_input_token_cost: "abc" } }] }),
		entry("string-efforts", { supported_reasoning_efforts: "low" }),
	];
	const { models } = await load({ [HUB_URL]: json([...malformed, ...hub]) });
	assert.deepEqual(
		ids(models),
		hub.map((m) => m.model_group),
	);
	assert.deepEqual(warnings, [`[pi-tritonai] Skipped malformed model hub entries: ${malformed.length}.`]);
});

test("uses the built-in models and says why when the hub is unusable", async (t) => {
	const cases: [string, Reply, string][] = [
		["HTTP 500", json({}, 500), "HTTP 500"],
		["HTML", () => new Response("<html>"), "invalid JSON"],
		["not an array", json({ data: hub }), "unexpected response"],
		["empty", json([]), "no matching models"],
		["only malformed entries", json([null]), "no matching models"],
		["network error", () => Promise.reject(new TypeError("fetch failed")), "request failed"],
		["timeout", () => Promise.reject(new DOMException("aborted", "TimeoutError")), "timed out"],
	];
	for (const [name, reply, reason] of cases) {
		await t.test(name, async () => {
			warnings = [];
			const { models } = await load({ [HUB_URL]: reply });
			assert.deepEqual(ids(models), FALLBACK_IDS);
			assert.deepEqual(getSupportedThinkingLevels(find(models, "api-glm-5.3-flash")), ["low", "high", "max"]);
			assert.deepEqual(warnings, [
				`[pi-tritonai] Could not load the model hub (${reason}). Using the built-in model list.`,
			]);
		});
	}
});

test("registers only the models that the key can use", async () => {
	process.env.TRITONAI_API_KEY = " sk-test\n";
	const { provider, models } = await load({
		[HUB_URL]: json(hub),
		[MODELS_URL]: accessTo("api-heavy", "api-muse-glimmer-30b", "nrp/gemma-4-31b"),
	});
	assert.deepEqual(ids(models), ["api-heavy", "api-muse-glimmer-30b"]);
	assert.equal(provider.apiKey, "$TRITONAI_API_KEY");
	assert.deepEqual(
		requests.toSorted((a, b) => a.url.localeCompare(b.url)),
		[
			{ url: HUB_URL, authorization: null },
			{ url: MODELS_URL, authorization: "Bearer sk-test" },
		],
	);
	assert.deepEqual(warnings, []);
});

test("the built-in models are also limited to what the key can use", async () => {
	process.env.TRITONAI_API_KEY = "sk-test";
	const { models } = await load({ [HUB_URL]: json({}, 503), [MODELS_URL]: accessTo("api-glm-5.3-flash") });
	assert.deepEqual(ids(models), ["api-glm-5.3-flash"]);
});

test("keeps every model when the access check gives no usable answer", async (t) => {
	const cases: [string, Reply][] = [
		["HTTP 401", json({ error: "invalid key" }, 401)],
		["unexpected body", json({ models: [] })],
		["network error", () => Promise.reject(new TypeError("fetch failed"))],
		["no known models", accessTo("local-model")],
	];
	for (const [name, reply] of cases) {
		await t.test(name, async () => {
			process.env.TRITONAI_API_KEY = "sk-test";
			warnings = [];
			const { models } = await load({ [HUB_URL]: json(hub), [MODELS_URL]: reply });
			assert.equal(models.length, hub.length);
			assert.equal(warnings.length, 1);
		});
	}
});

test("a key that is not a valid header value never reaches the warning", async () => {
	process.env.TRITONAI_API_KEY = "sk-secret\nvalue";
	const { models } = await load({ [HUB_URL]: json(hub) });
	assert.equal(models.length, hub.length);
	assert.equal(warnings.length, 1);
	assert.doesNotMatch(warnings.join(), /secret/);
});

test("TRITONAI_BASE_URL selects the API for chat and the access check", async () => {
	for (const [raw, expected] of [
		["", "https://tritonai-api.ucsd.edu/v1"],
		["  ", "https://tritonai-api.ucsd.edu/v1"],
		["http://localhost:8080/v1", "http://localhost:8080/v1"],
		[" http://localhost:8080/v1// ", "http://localhost:8080/v1"],
	] as const) {
		process.env.TRITONAI_BASE_URL = raw;
		process.env.TRITONAI_API_KEY = "sk-test";
		const { provider } = await load({ [HUB_URL]: json(hub), [`${expected}/models`]: accessTo("api-heavy") });
		assert.equal(provider.baseUrl, expected);
	}
});

test("rejects an unusable TRITONAI_BASE_URL without echoing it", async () => {
	for (const raw of ["nope", "ftp://user:secret@host/v1", "localhost:8080/v1"]) {
		process.env.TRITONAI_BASE_URL = raw;
		await assert.rejects(load({}), (error: Error) => {
			assert.match(error.message, /^Invalid TRITONAI_BASE_URL/);
			assert.doesNotMatch(error.message, /secret|8080/);
			return true;
		});
	}
});
