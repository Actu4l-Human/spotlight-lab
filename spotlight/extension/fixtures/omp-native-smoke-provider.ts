import { appendFileSync, realpathSync } from "node:fs";
import { basename, isAbsolute, relative, sep } from "node:path";

// The standalone OMP binary provides the runtime, not importable SDK packages.
type ToolCall = { type: "toolCall"; id: string; name: string; arguments: Record<string, string> };
type ToolEvent = {
	role: string; toolName: string; toolCallId: string; isError: boolean;
	input: Record<string, unknown>; content: { type: string; text?: string }[];
};
interface ExtensionAPI {
	on(type: "tool_call" | "tool_result", handler: (event: ToolEvent) => void): void;
	registerProvider(name: string, config: {
		api: string; baseUrl: string; apiKey: string; models: object[];
		streamSimple(model: { api: string; provider: string; id: string }, context: { messages: ToolEvent[]; systemPrompt?: string[] }): AsyncIterable<unknown>;
	}): void;
}

function within(dir: string, file: string): boolean {
	const rest = relative(dir, file);
	return rest !== "" && !isAbsolute(rest) && rest !== ".." && !rest.startsWith(`..${sep}`);
}

const uuidFile = /^[a-f\d]{8}-(?:[a-f\d]{4}-){3}[a-f\d]{12}\.txt$/i;

function checkSpill(dir: string | undefined, file: string): void {
	if (!dir || !isAbsolute(file) || !uuidFile.test(basename(file)) || !within(dir, file) || !within(dir, realpathSync(file))) {
		throw new Error("Scripted model refused a recovery path outside the test spill directory");
	}
}

function toolCall(id: string, name: string, args: ToolCall["arguments"]): ToolCall {
	return { type: "toolCall", id, name, arguments: args };
}

function bashRows(label: string, count: number): string {
	const args = Array.from({ length: count }, (_, index) => index + 1).join(" ");
	return `printf '${label} %03d ${"synthetic payload ".repeat(9)}end\\n' ${args}`;
}

export const bashCases = [
	["smoke_bash", bashRows("shell row", 72), "Print synthetic shell rows"],
	["smoke_bash_failed", `${bashRows("failed shell row", 72)} not-a-number`, "Print synthetic rows with one invalid numeric argument"],
	["smoke_bash_minimized", "ls -1 minimizer", "List synthetic fixture files"],
	["smoke_bash_artifact", bashRows("artifact shell row", 330), "Print enough synthetic rows for a native artifact"],
	["smoke_bash_oversized", "printf 'oversized-shell-line-%05000d\\n' 0", "Print one oversized synthetic line"],
] as const;

export default function (pi: ExtensionAPI) {
	const spillDir = process.env.SPOTLIGHT_SMOKE_SPILL_DIR;
	const restricted = process.env.SPOTLIGHT_SMOKE_RESTRICT_RECOVERY === "1";
	const capture = process.env.SPOTLIGHT_SMOKE_NATIVE_BASH_OUTPUT;
	if (capture) {
		// The fixture is loaded before Spotlight. Observe the native result without modifying it.
		pi.on("tool_result", event => {
			if (event.toolName !== "bash" || !bashCases.some(([id]) => id === event.toolCallId)) return;
			const text = event.content.find(block => block.type === "text")?.text;
			appendFileSync(capture, `${JSON.stringify([event.toolCallId, text])}\n`);
		});
	}
	let probePath: string | undefined;
	if (restricted) {
		pi.on("tool_call", event => {
			if (event.toolName === "read" && event.toolCallId === "smoke_probe" && event.input.path === probePath) {
				return { block: true, reason: "Synthetic recovery access denied" };
			}
		});
	}
	const plan = [toolCall("smoke_grep", "grep", { pattern: "record", path: ".", i: "Find the zirconiumchronometer record" })];
	if (!restricted) {
		plan.push(
			toolCall("smoke_glob", "glob", { path: "minimizer/item0[0-3]*.txt", i: "Find item019" }),
			toolCall("smoke_source", "read", { path: "whole.ts", i: "Find the zirconiumchronometer source declaration" }),
			toolCall("smoke_outline", "read", { path: "outlined.ts", i: "Inspect outlined source" }),
			...bashCases.map(([id, command, i]) => toolCall(id, "bash", { command, i })),
		);
	}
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
				const prompt = context.systemPrompt?.join("\n") ?? "";
				const check = /^Spotlight recovery check: read ([^\r\n]+):1-1:raw$/m.exec(prompt);
				if (check) {
					const file = check[1];
					checkSpill(spillDir, file);
					probePath = `${file}:1-1:raw`;
					call = toolCall("smoke_probe", "read", { path: probePath, i: "Check native recovery access" });
				}
			} else if (!restricted && !result.isError && ["smoke_grep", "smoke_glob", "smoke_source", "smoke_bash"].includes(result.toolCallId)) {
				const text = result.content.find(block => block.type === "text")?.text ?? "";
				const spill = /(?:^|\n)\[cut: ([^\r\n]+)\]\s*$/.exec(text)?.[1];
				if (spill) {
					checkSpill(spillDir, spill);
					const gap = Array.from(text.matchAll(/^… \[(\d+)-(\d+)\]$/gm))
						.find(match => Number(match[2]) > Number(match[1]));
					if (gap) {
						const start = Number(gap[1]);
						call = toolCall(`${result.toolCallId}_recovery`, "read", {
							path: `${spill}:${start}-${start + 1}:raw`, i: `Recover two omitted ${result.toolName} lines`,
						});
					}
				}
			}
			call ??= plan.find(step => !results.some(reply => reply.toolCallId === step.id));
			const message = {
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
			};
		},
	});
}
