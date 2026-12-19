import { createHash } from "node:crypto";
import { appendFileSync } from "node:fs";

export const inputFile = "hematite-recorder-fixture.txt";
export const inputIntent = "Locate the synthetic fluorite marker.";
export const readId = "recorder_native_read";

interface ExtensionAPI {
	registerProvider(name: string, config: {
		api: string; baseUrl: string; apiKey: string; models: object[];
		streamSimple(model: { api: string; provider: string; id: string }, context: {
			messages: { role: string }[]; systemPrompt?: string[];
		}): AsyncIterable<unknown>;
	}): void;
}

// The standalone OMP binary supplies the runtime. No model request leaves this process.
export default function recorderSmokeProvider(pi: ExtensionAPI) {
	const digestFile = process.env.SPOTLIGHT_SMOKE_PROMPT_DIGESTS;
	if (!digestFile) throw new Error("Offline fixture has no system-prompt digest path");
	pi.registerProvider("spotlight-recorder-smoke", {
		api: "spotlight-recorder-smoke-api",
		baseUrl: "http://127.0.0.1:1/",
		apiKey: "unused-offline-fixture",
		models: [{
			id: "scripted", name: "Offline recorder smoke", reasoning: false, input: ["text"],
			contextWindow: 32_000, maxTokens: 1_000,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		}],
		streamSimple(model, context) {
			const digest = createHash("sha256").update(JSON.stringify(context.systemPrompt ?? [])).digest("hex");
			appendFileSync(digestFile, `${digest}\n`);
			const call = context.messages.some(message => message.role === "toolResult") ? undefined : {
				type: "toolCall", id: readId, name: "read", arguments: { path: inputFile, i: inputIntent },
			};
			const message = {
				role: "assistant",
				content: call ? [call] : [{ type: "text", text: "Offline recorder smoke complete." }],
				api: model.api, provider: model.provider, model: model.id,
				usage: {
					input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0,
					cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
				},
				stopReason: call ? "toolUse" : "stop",
				timestamp: Date.now(),
			};
			return {
				async *[Symbol.asyncIterator]() {
					yield { type: "start", partial: message };
					if (call) yield { type: "toolcall_end", contentIndex: 0, toolCall: call, partial: message };
					yield { type: "done", reason: message.stopReason, message };
				},
				async result() { return message; },
			};
		},
	});
}
