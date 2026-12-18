/**
 * Spotlight recorder: an OMP extension that logs every tool result the agent sees, so we can train our own
 * scorer on real calls instead of synthetic pools.
 *
 * It does not shape anything. It watches `tool_result`, keeps the text the model is about to get, and writes
 * one JSONL row per call to the path in SPOTLIGHT_TRAIN_OUT. A separate script turns those rows into the
 * {state, source, items, questions} bodies gen_data.py sends to Whiskers, which is what makes the labels
 * real: the items are what a tool actually returned, and the probe is the call's own intent.
 *
 * Install:  omp -e ./spotlight/extension/spotlight-train.ts
 * Env:      SPOTLIGHT_TRAIN_OUT   where to append rows (default ./spotlight-train.jsonl)
 *           SPOTLIGHT_TRAIN_MIN   minimum chars before a result is recorded (default 400)
 */

import { appendFileSync, mkdirSync } from "node:fs";
import { dirname } from "node:path";
/**
 * The slice of the extension API this file uses. The real `ExtensionAPI` lives in
 * `@oh-my-pi/pi-coding-agent`, which is not resolvable from this checkout; declaring the two members we
 * call keeps the file typechecked here and still matches the runtime contract.
 */
interface ExtensionAPI {
	on(event: "tool_call", handler: (event: unknown) => void): void;
	on(event: "tool_result", handler: (event: unknown) => Promise<void> | void): void;
}

const OUT = process.env.SPOTLIGHT_TRAIN_OUT ?? "spotlight-train.jsonl";
const MIN_CHARS = Number(process.env.SPOTLIGHT_TRAIN_MIN ?? "400");

/** Tools whose results are worth recording: the ones Spotlight would shape. */
const RECORD_TOOLS: Record<string, true> = {
	read: true,
	bash: true,
	eval: true,
	grep: true,
	find: true,
	glob: true,
	edit: true,
	task: true,
	wait: true,
};

interface ToolCallEvent {
	toolCallId?: unknown;
	toolName?: unknown;
	input?: unknown;
}

interface ToolResultEvent {
	toolCallId?: unknown;
	toolName?: unknown;
	isError?: unknown;
	content?: unknown;
}

function textOf(value: unknown): string {
	if (!Array.isArray(value)) return "";
	return value
		.filter((part): part is { type?: unknown; text?: unknown } => typeof part === "object" && part !== null)
		.filter(part => part.type === "text")
		.map(part => String(part.text ?? ""))
		.join("\n");
}

function intentOf(event: ToolCallEvent): string {
	const input = event.input;
	if (typeof input === "object" && input !== null && "i" in input) {
		const intent = input.i;
		if (typeof intent === "string" && intent) return intent;
	}
	return typeof event.toolName === "string" ? event.toolName : "";
}

export function register(pi: ExtensionAPI) {
	// The intent of the call under way, keyed by tool call id, so a result can be labelled with what the
	// agent was asking for. `i` is the intent field experiment sessions use; fall back to the tool name.
	const intents = new Map<string, string>();

	pi.on("tool_call", event => {
		const call = event as ToolCallEvent;
		if (typeof call.toolCallId === "string") intents.set(call.toolCallId, intentOf(call));
	});

	pi.on("tool_result", async event => {
		try {
			const result = event as ToolResultEvent;
			const tool = typeof result.toolName === "string" ? result.toolName : "";
			if (!Object.hasOwn(RECORD_TOOLS, tool) || result.isError) return;
			const text = textOf(result.content);
			if (text.length < MIN_CHARS) return;

			const callId = typeof result.toolCallId === "string" ? result.toolCallId : null;
			mkdirSync(dirname(OUT), { recursive: true });
			appendFileSync(
				OUT,
				JSON.stringify({
					at: Date.now(),
					tool,
					callId,
					intent: (callId && intents.get(callId)) || "",
					source: tool,
					text,
					lines: text.split("\n").length,
				}) + "\n",
			);
			if (callId) intents.delete(callId);
		} catch {
			// A recorder that throws would block the tool; never let one do that.
		}
	});
}
