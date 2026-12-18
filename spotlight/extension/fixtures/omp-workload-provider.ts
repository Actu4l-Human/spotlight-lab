import { appendFileSync, realpathSync } from "node:fs";
import { basename, isAbsolute, relative, sep } from "node:path";

export const corpus = [
	"01-review.md", "03-own-model.md", "model/RESULTS.md",
	"extension/spills.ts", "extension/spotlight-train.ts", "extension/window.ts",
];
export const tools = ["read", "grep", "glob"] as const;
export const prompt = "Find documented probe behavior and local scorer guidance, identify the implementation files, then check spill safety and how window selection preserves neighbouring signatures.";

export const workload = [
	{
		id: "workload_grep", name: "grep", args: {
			pattern: "\\bprobe\\b", path: ".", glob: "*.md", i: "Find free text probe behavior and cost per question",
		},
		evidence: ["The probe is free text, not a template.", "Cost is per question, not per item set."],
	},
	{
		id: "workload_read", name: "read", args: {
			path: "03-own-model.md", i: "Find advice on untrusted tool text and training data for a small lexical encoder",
		},
		evidence: ["Treat tool text as untrusted data.", "Compare stable lexical features and a small encoder."],
	},
	{
		id: "workload_glob", name: "glob", args: {
			pattern: "**/*.ts", path: "extension", i: "Find files implementing spill storage and window selection",
		},
		evidence: ["spills.ts", "window.ts"],
	},
	{
		id: "workload_storage", name: "grep", args: {
			path: "extension/spills.ts", pattern: "throw|marker\\(|unlinkSync|linkSync|lease\\(|privateMode\\(",
			i: "Identify how unsafe Spotlight ancestors are rejected and publication prevents overwriting",
		},
		evidence: ["Unsafe Spotlight spill ancestor", "linkSync(temp, path)"],
	},
	{
		id: "workload_selection", name: "grep", args: {
			path: "extension/window.ts", pattern: "lineCap|BRACKETS|prefixLength|candidate\\(|withContext|attempt\\(|row\\.file|row\\.dir",
			i: "Inspect how BRACKETS and prefixLength affect neighbouring signature selection",
		},
		evidence: ["BRACKETS.test(before.preview.slice(before.prefixLength).trim())", "if (withContext)"],
	},
] as const;

export type ToolCall = { type: "toolCall"; id: string; name: string; arguments: Record<string, string> };
type Block = { type: string; text?: string };
type Message = { role: string; toolCallId?: string; toolName?: string; isError?: boolean; content: Block[] };
type ToolEvent = { toolCallId: string };
export type ToolReply = { id: string; tool: string; isError: boolean; text: string };
export type Frame = { guidance: string; recent?: ToolReply; toolIds: string[]; call?: ToolCall; callMs?: number };
interface ExtensionAPI {
	on(type: "tool_execution_start" | "tool_execution_end", handler: (event: ToolEvent) => void): void;
	registerProvider(name: string, config: {
		api: string; baseUrl: string; apiKey: string; models: object[];
		streamSimple(model: { api: string; provider: string; id: string }, context: { messages: Message[]; systemPrompt?: string[] }): AsyncIterable<unknown>;
	}): void;
}

function within(dir: string, file: string): boolean {
	const rest = relative(dir, file);
	return rest !== "" && !isAbsolute(rest) && rest !== ".." && !rest.startsWith(`..${sep}`);
}

export function checkSpill(dir: string, file: string): void {
	if (!isAbsolute(file) || !/^[a-f\d]{8}-(?:[a-f\d]{4}-){3}[a-f\d]{12}\.txt$/i.test(basename(file)) ||
		!within(dir, file) || !within(realpathSync(dir), realpathSync(file))) {
		throw new Error("Offline model refused a path outside the isolated spill directory");
	}
}

const read = (id: string, path: string, i: string): ToolCall => ({ type: "toolCall", id, name: "read", arguments: { path, i } });

function recovery(step: typeof workload[number], result: ToolReply, replies: ToolReply[], spillDir: string): ToolCall | undefined {
	const acquired = replies.filter(reply => reply.id.startsWith(`${step.id}_recover_`));
	if (result.isError || acquired.some(reply => reply.isError) ||
		step.evidence.every(needle => result.text.includes(needle) || acquired.some(reply => reply.text.includes(needle)))) return;
	const footer = /(?:^|\r?\n)\[cut: ([^\r\n]+)\]\s*$/.exec(result.text);
	if (!footer) return;
	const batch = 12;
	const previous = acquired.at(-1);
	const next = previous ? Number(previous.id.slice(previous.id.lastIndexOf("_") + 1)) + batch : 1;
	let row = 1;
	let start: number | undefined;
	for (const line of result.text.slice(0, footer.index).split(/\r?\n/)) {
		const gap = /^(?:… \[|↺ :)(\d+)-(\d+)\]?$/.exec(line);
		const from = gap ? Number(gap[1]) : row;
		const to = gap ? Number(gap[2]) : row;
		row = to + 1;
		if (start === undefined && to >= next && (gap || line.endsWith(" … [line clipped]"))) start = Math.max(next, from);
	}
	if (start === undefined) return;
	// Scan bounded bands of the advertised output, including adjacent gaps in
	// the same read. The script knows the labels, not their original coordinates.
	checkSpill(spillDir, footer[1]);
	return read(`${step.id}_recover_${start}`, `${footer[1]}:${start}-${Math.min(start + batch - 1, row - 1)}:raw`,
		`Recover omitted ${step.name} evidence`);
}

export default function (pi: ExtensionAPI): void {
	const spillDir = process.env.SPOTLIGHT_WORKLOAD_SPILLS;
	const trace = process.env.SPOTLIGHT_WORKLOAD_TRACE;
	if (!spillDir || !trace) throw new Error("Run the workload provider through workload.ts");
	const starts = new Map<string, number>();
	let callMs: number | undefined;
	pi.on("tool_execution_start", event => { starts.set(event.toolCallId, performance.now()); });
	pi.on("tool_execution_end", event => {
		const start = starts.get(event.toolCallId);
		callMs = start === undefined ? undefined : performance.now() - start;
	});
	pi.registerProvider("spotlight-workload", {
		api: "spotlight-workload-api",
		baseUrl: "http://127.0.0.1:1/",
		apiKey: "unused-offline-fixture",
		models: [{ id: "scripted", name: "Offline workload", reasoning: false, input: ["text"], contextWindow: 64_000, maxTokens: 1_000,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 } }],
		streamSimple(model, context) {
			const system = context.systemPrompt ?? [];
			const results = context.messages.flatMap((message): ToolReply[] => message.role === "toolResult" ? [{
				id: message.toolCallId!, tool: message.toolName!, isError: !!message.isError,
				text: message.content.filter(block => block.type === "text").map(block => block.text ?? "").join("\n"),
			}] : []);
			let call: ToolCall | undefined;
			if (!results.length) {
				const probe = /^Spotlight recovery check: read ([^\r\n]+):1-1:raw$/m.exec(system.join("\n"));
				if (probe) {
					checkSpill(spillDir, probe[1]);
					call = read("workload_probe", `${probe[1]}:1-1:raw`, "Check native recovery access");
				}
			}
			for (const step of workload) {
				if (call) break;
				const result = results.find(reply => reply.id === step.id);
				call = result ? recovery(step, result, results, spillDir)
					: { type: "toolCall", id: step.id, name: step.name, arguments: step.args };
			}
			const guidance = system.filter(part => part.startsWith("Local Spotlight:") || part.includes("\nSpotlight recovery check: read ")).join("\n");
			const frame: Frame = { guidance, recent: results.at(-1), toolIds: results.map(reply => reply.id), call, callMs };
			appendFileSync(trace, `${JSON.stringify(frame)}\n`);
			const message = {
				role: "assistant", content: call ? [call] : [{ type: "text", text: "Offline workload complete." }],
				api: model.api, provider: model.provider, model: model.id,
				usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0,
					cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
				stopReason: call ? "toolUse" : "stop", timestamp: Date.now(),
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
