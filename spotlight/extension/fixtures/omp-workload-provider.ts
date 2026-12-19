import { appendFileSync, realpathSync } from "node:fs";
import { basename, isAbsolute, relative, sep } from "node:path";

export const tools = ["read", "grep", "glob"] as const;
export type Step = {
	id: string; name: typeof tools[number]; args: Record<string, string>; evidence: readonly string[];
	expect?: "cut" | "unchanged"; repeatOf?: string; exerciseRecovery?: boolean;
};
export type Task = { id: string; corpus: readonly string[]; prompt: string; steps: readonly Step[] };

const legacy = [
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
] as const satisfies readonly Step[];

const holdoutSearch = {
	path: "model", pattern: "request.level|held.out|tokenizer|padding|def .*request|def .*metric",
};

export const tasks: readonly Task[] = [
	{
		id: "legacy",
		corpus: ["01-review.md", "03-own-model.md", "model/RESULTS.md", "extension/spills.ts", "extension/spotlight-train.ts", "extension/window.ts"],
		prompt: "Find documented probe behavior and local scorer guidance, identify the implementation files, then check spill safety and how window selection preserves neighbouring signatures.",
		steps: legacy,
	},
	{
		id: "holdout",
		corpus: ["model/RESULTS.md", "model/crossenc.py", "model/test_training.py", "model/train.py"],
		prompt: "Audit the offline model results: determine how training requests are split, whether the holdout measures unseen content and how the checkpoint tokenizer handles padding.",
		steps: [
			{
				id: "holdout_find", name: "grep", expect: "cut", args: {
					...holdoutSearch, i: "Find request-level splitting and evaluation metrics in the training implementation",
				}, evidence: ["held_out = min(len(ids) - 1", "def ranking_metrics("],
			},
			{
				id: "holdout_report", name: "read", expect: "cut", args: {
					path: "model/RESULTS.md", i: "Check familiar material, the holdout content limitation and checkpoint tokenizer compatibility",
				}, evidence: ["No request contributes rows to both partitions.", "Held-out **requests** are not held-out **content**.", "train a new checkpoint to use the versioned loader."],
			},
			{
				id: "holdout_repeat", name: "grep", expect: "cut", repeatOf: "holdout_find", args: {
					...holdoutSearch, i: "Revisit the same matches for process-independent tokenization, padding and loader tests",
				}, evidence: ["process-independent mapping; zero is padding only.", "test_tokenizer_versioned_vector_is_process_stable_and_never_uses_pad"],
			},
			{
				id: "holdout_files", name: "glob", expect: "unchanged", args: {
					path: "model", pattern: "*.py", i: "Identify the offline training and test entry points",
				}, evidence: ["crossenc.py", "test_training.py"],
			},
		],
	},
	{
		id: "spill-safety",
		corpus: ["01-review.md", "extension/spills.ts"],
		prompt: "Trace spill storage from design to code. Verify retention while sessions are active, that publish does not overwrite an existing result, and how failed publication cleans up.",
		steps: [
			{
				id: "spill_design", name: "read", expect: "unchanged", args: {
					path: "01-review.md:143-160", i: "Read the documented shaping pipeline before examining local persistence",
				}, evidence: ["The shaping pipeline"],
			},
			{
				id: "spill_search", name: "grep", expect: "cut", exerciseRecovery: true, args: {
					path: "extension/spills.ts", pattern: "throw|marker\\(|unlinkSync|linkSync|lease\\(|privateMode\\(|prune|#publish|Sweep|mtime|size",
					i: "Trace which spill ancestors are rejected, how active sessions are protected during prune, and atomic publication",
				}, evidence: ["Unsafe Spotlight spill ancestor", "#prune(protectedSession", "linkSync(temp, path)"],
			},
			{
				id: "spill_publish", name: "read", expect: "unchanged", args: {
					path: "extension/spills.ts:290-316:raw", i: "Check publication and cleanup of the pending file without outlining",
				}, evidence: ["linkSync(temp, path)", "remove(temp)"],
			},
			{
				id: "spill_lock", name: "grep", expect: "unchanged", args: {
					path: "extension/spills.ts", pattern: 'function marker|openSync\\(path, "wx"',
					i: "Check how the exclusive marker is opened",
				}, evidence: ['openSync(path, "wx", 0o600)'],
			},
		],
	},
	{
		id: "recorder-quickcheck",
		corpus: ["README.md", "extension/spotlight-train.ts"],
		prompt: "Find the opt-in recorder, check the default capture threshold, and confirm whether it overwrites an existing output file.",
		steps: [
			{
				id: "recorder_find", name: "glob", expect: "unchanged", args: {
					path: "extension", pattern: "spotlight-train.ts", i: "Locate the optional local recorder",
				}, evidence: ["spotlight-train.ts"],
			},
			{
				id: "recorder_doc", name: "read", expect: "unchanged", args: {
					path: "README.md:47-56", i: "Check recorder defaults and whether existing files can be overwritten",
				}, evidence: ["SPOTLIGHT_TRAIN_MIN` defaults to 400 characters", "Existing files are never overwritten."],
			},
			{
				id: "recorder_code", name: "grep", expect: "unchanged", args: {
					path: "extension/spotlight-train.ts", pattern: 'SPOTLIGHT_TRAIN_MIN|openSync\\(path, "wx"',
					i: "Verify the default minimum and exclusive output-file creation in code",
				}, evidence: ["process.env.SPOTLIGHT_TRAIN_MIN ?? 400", 'openSync(path, "wx", 0o600)'],
			},
		],
	},
];

export type ToolCall = { type: "toolCall"; id: string; name: string; arguments: Record<string, string> };
type Block = { type: string; text?: string; id?: string };
type Message = { role: string; toolCallId?: string; toolName?: string; isError?: boolean; content: Block[] };
type ToolEvent = { toolCallId: string };
export type ToolReply = { id: string; tool: string; isError: boolean; text: string };
export type Frame = { guidance: string; changes: ToolReply[]; toolIds: string[]; callIds: string[]; call?: ToolCall; callMs?: number };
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

const spillName = /^(?:[A-Za-z0-9_-]{22}|[a-f\d]{8}-(?:[a-f\d]{4}-){3}[a-f\d]{12})\.txt$/i;
export const cutoff = /(?:^|\r?\n)\[cut: ([^\r\n]+)\]\s*$/;
const probePrompt = /^Spotlight recovery check: read ([^\r\n]+):1-1:raw\r?$/m;
export const probeId = "workload_probe";

export function checkSpill(dir: string, file: string): void {
	if (!isAbsolute(file) || !spillName.test(basename(file)) ||
		!within(dir, file) || !within(realpathSync(dir), realpathSync(file))) {
		throw new Error("Offline model refused a path outside the isolated spill directory");
	}
}

const read = (id: string, path: string, i: string): ToolCall => ({ type: "toolCall", id, name: "read", arguments: { path, i } });

export const isRecovery = (step: Step, id: string) => id.startsWith(`${step.id}_recover_`);

function recovery(step: Step, result: ToolReply, replies: Map<string, ToolReply>, completed: Map<string, ToolReply>, spillDir: string): ToolCall | undefined {
	const acquired = [...completed.values()].filter(reply => isRecovery(step, reply.id));
	const evidence = [...replies.values()].filter(reply => reply.id === step.id || isRecovery(step, reply.id) ||
		(step.repeatOf !== undefined && (reply.id === step.repeatOf || reply.id.startsWith(`${step.repeatOf}_recover_`))));
	if (result.isError || acquired.length >= 8 || acquired.some(reply => reply.isError) ||
		((!step.exerciseRecovery || acquired.length > 0) &&
			step.evidence.every(needle => evidence.some(reply => !reply.isError && reply.text.includes(needle))))) return;
	const footer = cutoff.exec(result.text);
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
	const task = tasks.find(task => task.id === process.env.SPOTLIGHT_WORKLOAD_TASK);
	if (!spillDir || !trace || !task) throw new Error("Run the workload provider through workload.ts");
	const starts = new Map<string, number>();
	const times = new Map<string, number>();
	const firstResults = new Map<string, ToolReply>();
	let previous = new Map<string, ToolReply>();
	let previousCall: ToolCall | undefined;
	let stepIndex = 0;
	pi.on("tool_execution_start", event => { starts.set(event.toolCallId, performance.now()); });
	pi.on("tool_execution_end", event => {
		const start = starts.get(event.toolCallId);
		if (start !== undefined) times.set(event.toolCallId, performance.now() - start);
		starts.delete(event.toolCallId);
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
			const visible = new Map(results.map(reply => [reply.id, reply]));
			for (const reply of results) if (!firstResults.has(reply.id)) firstResults.set(reply.id, reply);
			let call: ToolCall | undefined;
			if (!previousCall) {
				const probe = system.map(part => probePrompt.exec(part)).find(Boolean);
				if (probe) {
					checkSpill(spillDir, probe[1]);
					call = read(probeId, `${probe[1]}:1-1:raw`, "Check native recovery access");
				}
			}
			while (!call && stepIndex < task.steps.length) {
				const step = task.steps[stepIndex];
				const result = firstResults.get(step.id);
				if (!result) call = { type: "toolCall", id: step.id, name: step.name, arguments: step.args };
				else {
					call = recovery(step, result, visible, firstResults, spillDir);
					if (!call) stepIndex++;
				}
			}
			const guidance = system.filter(part => part.startsWith("Local Spotlight:") || probePrompt.test(part)).join("\n");
			const changes = results.filter(reply => {
				const prior = previous.get(reply.id);
				return !prior || prior.text !== reply.text || prior.isError !== reply.isError;
			});
			const callIds = context.messages.flatMap(message => message.role === "assistant"
				? message.content.flatMap(block => block.type === "toolCall" && block.id ? [block.id] : []) : []);
			const frame: Frame = { guidance, changes, toolIds: [...visible.keys()], callIds, call, callMs: previousCall && times.get(previousCall.id) };
			previous = visible;
			previousCall = call;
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
