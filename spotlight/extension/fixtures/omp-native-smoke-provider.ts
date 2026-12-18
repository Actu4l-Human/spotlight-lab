import { realpathSync } from "node:fs";
import { isAbsolute, relative, sep } from "node:path";
import type { AssistantMessage, AssistantMessageEventStream, ToolCall } from "@oh-my-pi/pi-ai";
import type { ExtensionAPI } from "@oh-my-pi/pi-coding-agent";

function within(dir: string, file: string): boolean {
	const rest = relative(dir, file);
	return rest !== "" && !isAbsolute(rest) && rest !== ".." && !rest.startsWith(`..${sep}`);
}

export default function (pi: ExtensionAPI) {
	const spillDir = process.env.SPOTLIGHT_SMOKE_SPILL_DIR;
	pi.registerProvider("spotlight-smoke", {
		api: "spotlight-smoke-api",
		baseUrl: "http://127.0.0.1:1/",
		apiKey: "unused-offline-fixture",
		models: [{
			id: "scripted",
			name: "Offline scripted test",
			reasoning: false,
			input: ["text"],
			contextWindow: 32_000,
			maxTokens: 1_000,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		}],
		streamSimple(model, context) {
			const results = context.messages.filter(message => message.role === "toolResult");
			const result = results.at(-1);
			let call: ToolCall | undefined;
			if (!result) {
				call = {
					type: "toolCall", id: "smoke_grep", name: "grep",
					arguments: { pattern: "record", path: ".", i: "Find the zirconiumchronometer record" },
				};
			} else if (results.length === 1 && result.toolName === "grep" && !result.isError && spillDir) {
				const text = result.content.find(block => block.type === "text")?.text ?? "";
				const spill = /(?:^|\n)\[cut: ([^\r\n]+)\]\s*$/.exec(text)?.[1];
				if (spill && isAbsolute(spill)) {
					const gap = Array.from(text.matchAll(/^… \[(\d+)-(\d+)\]$/gm))
						.find(match => Number(match[2]) > Number(match[1]));
					if (gap && within(spillDir, spill) && within(spillDir, realpathSync(spill))) {
						const start = Number(gap[1]);
						call = {
							type: "toolCall", id: "smoke_read", name: "read",
							arguments: { path: `${spill}:${start}-${start + 1}:raw`, i: "Recover two omitted grep lines" },
						};
					}
				}
			}
			const message: AssistantMessage = {
				role: "assistant",
				content: call ? [call] : [{ type: "text", text: "Offline smoke turn complete." }],
				api: model.api,
				provider: model.provider,
				model: model.id,
				usage: {
					input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0,
					cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
				},
				stopReason: call ? "toolUse" : "stop",
				timestamp: Date.now(),
			};
			// The standalone OMP binary does not necessarily expose its SDK as an importable package.
			return {
				async *[Symbol.asyncIterator]() {
					yield { type: "start", partial: message };
					if (call) yield { type: "toolcall_end", contentIndex: 0, toolCall: call, partial: message };
					yield { type: "done", reason: message.stopReason, message };
				},
				async result() { return message; },
			} as AssistantMessageEventStream;
		},
	});
}
