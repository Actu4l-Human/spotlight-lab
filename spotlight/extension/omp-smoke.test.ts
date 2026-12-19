import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, realpathSync, writeFileSync } from "node:fs";
import { rm } from "node:fs/promises";
import { setTimeout as delay } from "node:timers/promises";
import { tmpdir } from "node:os";
import { isAbsolute, join, relative, sep } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { bashCases } from "./fixtures/omp-native-smoke-provider";

const provider = fileURLToPath(new URL("./fixtures/omp-native-smoke-provider.ts", import.meta.url));
const shaper = fileURLToPath(new URL("./spotlight-ext.ts", import.meta.url));
const rare = "zirconiumchronometer";

type Event = {
	type: string;
	message?: {
		role: string;
		toolCallId?: string;
		toolName?: string;
		isError?: boolean;
		details?: { summary?: unknown; exitCode?: number; meta?: { minimized?: unknown; truncation?: unknown } };
		content: { type: string; text?: string; id?: string; name?: string; arguments?: { path?: string } }[];
	};
};

function results(events: Event[]) {
	return events.flatMap(event => event.type === "message_end" && event.message?.role === "toolResult" ? [event.message] : []);
}

function result(events: Event[], id: string, tool: string, isError = false) {
	const message = results(events).find(reply => reply.toolCallId === id);
	assert.ok(message, `OMP did not produce a result for ${id}`);
	assert.equal(message.toolName, tool);
	assert.equal(message.isError, isError, `Unexpected error status for ${id}`);
	const text = message.content.find(block => block.type === "text")?.text;
	assert.ok(text, `OMP returned no text for ${id}`);
	return { text, details: message.details };
}

function readPath(events: Event[], id: string): string {
	for (const event of events) {
		if (event.type !== "message_end" || event.message?.role !== "assistant") continue;
		const call = event.message.content.find(block => block.type === "toolCall" && block.id === id);
		if (!call) continue;
		assert.equal(call.name, "read");
		assert.ok(call.arguments?.path, `${id} did not supply a native read path`);
		return call.arguments.path;
	}
	assert.fail(`The scripted model did not issue ${id}`);
}

function assertWithin(dir: string, path: string): void {
	const rest = relative(dir, path);
	assert.ok(isAbsolute(path) && rest && !isAbsolute(rest) && rest !== ".." && !rest.startsWith(`..${sep}`),
		"Spotlight recovery must target a file inside the isolated spill directory");
}

function assertProbe(events: Event[], spillDir: string, denied = false): void {
	assert.equal(results(events)[0]?.toolCallId, "smoke_probe", "The guided check must precede every other tool");
	const path = readPath(events, "smoke_probe");
	const probe = /^([^\r\n]+[\\/][\w-]{22}\.txt):1-1:raw$/.exec(path);
	assert.ok(probe, "The guided check must be a raw one-line read of a compact marker");
	assertWithin(spillDir, probe[1]);
	const { text } = result(events, "smoke_probe", "read", denied);
	if (denied) assert.match(text, /Synthetic recovery access denied/);
	else {
		assert.match(text, /^[a-f\d]{12}$/);
		assert.equal(text, readFileSync(probe[1], "utf8"), "Native read did not return the exact marker");
	}
}

function assertRecovery(events: Event[], spillDir: string, id: string, original: string, shaped: string): void {
	assert.ok(shaped.length <= original.length - 200, `Spotlight did not materially shorten ${id}`);
	const footer = /(?:^|\n)\[cut: ([^\r\n]+)\]$/.exec(shaped.trimEnd());
	assert.ok(footer, `${id} did not return a recovery footer`);
	const path = footer[1];
	assertWithin(spillDir, path);
	const spill = realpathSync(path);
	assertWithin(spillDir, spill);
	assert.ok(readFileSync(spill, "utf8") === original, `${id} spill did not retain the original native result`);

	const read = readPath(events, `${id}_recovery`);
	const range = /:(\d+)-(\d+):raw$/.exec(read);
	assert.ok(range, `${id} did not yield a usable two-line gap`);
	const start = Number(range[1]), end = Number(range[2]);
	assert.equal(end, start + 1);
	assert.equal(read, `${path}:${start}-${end}:raw`, "Native read did not target the published spill");
	const originalLines = original.split(/\r?\n/);
	const expectedLines = originalLines.slice(start - 1, end);
	assert.equal(expectedLines.length, 2);
	assert.ok(!shaped.includes(expectedLines.join("\n")), `${id} returned lines that should have been omitted`);
	const expected = expectedLines.join("\n") + (end < originalLines.length ? "\n" : "");
	assert.ok(result(events, `${id}_recovery`, "read").text === expected, `Native read did not return exact omitted ${id} lines`);
}

// The provider only scripts model decisions. OMP executes real tools under always-ask;
// only the fixed, explicitly authorized commands can run in this temporary profile.
test("OMP shapes recoverable native results and preserves denied, outlined, failed and pre-shaped results", { timeout: 30_000 }, t => {
	const root = realpathSync(mkdtempSync(join(tmpdir(), "spotlight-omp-smoke-")));
	t.after(async () => {
		for (let attempt = 0;; attempt++) {
			try { await rm(root, { recursive: true, force: true }); return; }
			catch (error) {
				// Windows can hold the temporary daemon's DLL and database until its idle exit.
				if (attempt === 3 || !(error instanceof Error) || !("code" in error) || error.code !== "EPERM") throw error;
				await delay(100);
			}
		}
	});
	const cwd = join(root, "workspace");
	const home = join(root, "home");
	const agentDir = join(home, ".omp", "agent");
	mkdirSync(agentDir, { recursive: true });
	mkdirSync(cwd);
	assert.ok(bashCases.every(([, command]) => !command.includes("*")), "Native fixture approval rules must be exact commands");
	writeFileSync(join(agentDir, "config.yml"), [
		"spotlight: { experiment: { enabled: false } }",
		"telemetry: { otlpExportEnabled: false }",
		"startup: { checkUpdate: false }",
		"update: { auto: false }",
		'marketplace: { autoUpdate: "off" }',
		"mcp: { shared: false }",
		"tools: { outputMaxColumns: 0, artifactSpillThreshold: 50, artifactHeadBytes: 2, artifactTailBytes: 16 }",
		`bash: ${JSON.stringify({ direnv: "off", patterns: bashCases.map(([, match]) => ({ match, approval: "allow" })) })}`,
	].join("\n"));
	// Stay below native grep's per-file cap while exercising its filename headings.
	const rows = Array.from({ length: 27 }, (_, index) =>
		`record ${String(index + 1).padStart(2, "0")} ${index === 13 ? rare : "ordinary"} ${"synthetic payload ".repeat(8)}end`,
	);
	// Matching siblings at each depth prevent OMP's path tree from folding the ancestors.
	mkdirSync(join(cwd, "src", "tools", "native"), { recursive: true });
	writeFileSync(join(cwd, "src", "parent.txt"), "record parent\n");
	writeFileSync(join(cwd, "src", "tools", "sibling.txt"), "record sibling\n");
	for (const [index, name] of ["01-earlier.txt", "src/tools/native/02-records.txt", "03-later.txt"].entries()) {
		writeFileSync(join(cwd, name), `${rows.slice(index * 9, (index + 1) * 9).join("\n")}\n`);
	}
	const source = Array.from({ length: 40 }, (_, index) =>
		`export const item${index} = "${index === 20 ? `${rare} ` : ""}${"synthetic payload ".repeat(8)}end";`,
	);
	writeFileSync(join(cwd, "whole.ts"), `${source.join("\n")}\n`);
	const body = source.slice(0, 12).map(line => `  ${line.slice("export ".length)}`).join("\n");
	const outline = Array.from({ length: 20 }, (_, index) =>
		`export function syntheticRoutineWithDeliberatelyLongName${String(index).padStart(2, "0")}() {\n${body}\n  return item0;\n}`,
	);
	writeFileSync(join(cwd, "outlined.ts"), `${outline.join("\n\n")}\n`);
	const listing = join(cwd, "minimizer");
	mkdirSync(listing);
	for (let index = 0; index < 180; index++) {
		writeFileSync(join(listing, `item${String(index).padStart(3, "0")}-${"synthetic-".repeat(10)}.txt`), "");
	}

	// Allowlist OS launch necessities, never spread the parent's env into OMP.
	const env: NodeJS.ProcessEnv = {
		PATH: process.env.PATH, PATHEXT: process.env.PATHEXT, SystemRoot: process.env.SystemRoot,
		WINDIR: process.env.WINDIR, ComSpec: process.env.ComSpec,
		HOME: home, USERPROFILE: home, APPDATA: home, LOCALAPPDATA: home,
		XDG_CONFIG_HOME: home, XDG_DATA_HOME: home, XDG_CACHE_HOME: home, XDG_STATE_HOME: home,
		TMPDIR: root, TEMP: root, TMP: root, PI_CODING_AGENT_DIR: agentDir,
		OTEL_SDK_DISABLED: "true", NO_COLOR: "1", PI_INTENT_TRACING: "1",
		OMP_DAEMON_IDLE_GRACE_MS: "50",
	};
	const common = [
		"--mode", "json", "--no-session", "--offline", "--no-prewalk", "--no-title", "--no-lsp",
		"--no-extensions", "--no-skills", "--no-rules", "--no-context-files", "--tools", "grep,glob,read,bash",
		"--approval-mode", "always-ask", "--model", "spotlight-smoke/scripted", "--extension", provider,
	];
	function run(mode: "baseline" | "shaped" | "restricted") {
		const withShaper = mode !== "baseline";
		const spillDir = join(home, `spills-${mode}`);
		const capture = join(home, `native-bash-${mode}.jsonl`);
		mkdirSync(spillDir, { mode: 0o700 });
		const fixtureEnv: NodeJS.ProcessEnv = { ...env, SPOTLIGHT_SMOKE_SPILL_DIR: spillDir };
		if (withShaper) {
			fixtureEnv.SPOTLIGHT_EXT = "1";
			fixtureEnv.SPOTLIGHT_EXT_CONFIG = JSON.stringify({ spillDir, tools: ["*"], budget: { other: 1000, program: 3200 } });
		}
		if (mode === "restricted") fixtureEnv.SPOTLIGHT_SMOKE_RESTRICT_RECOVERY = "1";
		if (mode === "shaped") fixtureEnv.SPOTLIGHT_SMOKE_NATIVE_BASH_OUTPUT = capture;
		const execution = spawnSync("omp", [
			...common, ...(withShaper ? ["--extension", shaper] : []), "Find and recover the synthetic record.",
		], {
			cwd, encoding: "utf8", timeout: 8_000, maxBuffer: 8 * 1024 * 1024, stdio: ["ignore", "pipe", "pipe"],
			env: fixtureEnv,
		});
		if (execution.error && "code" in execution.error && execution.error.code === "ENOENT") return undefined;
		if (execution.error) throw execution.error;
		const stderr = execution.stderr.replaceAll("\\", "/")
			.replaceAll(root.replaceAll("\\", "/"), "<smoke>")
			.replaceAll(provider.replaceAll("\\", "/"), "<offline provider>")
			.replaceAll(shaper.replaceAll("\\", "/"), "<spotlight extension>")
			.replace(/[\x00-\x08\x0b-\x1f\x7f]/g, "").trim();
		assert.equal(execution.status, 0, `OMP exited unsuccessfully: ${stderr.slice(0, 500)}`);
		const events = execution.stdout.split(/\r?\n/).filter(Boolean).map(line => {
			try { return JSON.parse(line) as Event; }
			catch { throw new Error("OMP smoke process emitted non-JSON output"); }
		});
		return { events, spillDir, capture };
	}

	const baseline = run("baseline");
	if (!baseline) return t.skip("OMP executable not found on PATH");
	assert.equal(results(baseline.events)[0]?.toolCallId, "smoke_grep", "Baseline should not probe recovery");
	const original = result(baseline.events, "smoke_grep", "grep").text;
	assert.ok(rows.every(row => original.includes(row)) && original.includes("02-records.txt"),
		"The native grep fixture must include every match and the middle filename without upstream truncation");
	const chain = /^# src\/\r?$[\s\S]*?^## tools\/\r?$[\s\S]*?^### native\/\r?$[\s\S]*?^#### 02-records\.txt(?:#\S+)?\r?$([^#]*?)zirconiumchronometer/m;
	assert.match(original, chain, "Native grep did not produce the nested file and match");
	const whole = result(baseline.events, "smoke_source", "read").text;
	assert.ok(whole.trimEnd() === source.join("\n"), "The whole-file fixture was not returned in full");
	const outlined = result(baseline.events, "smoke_outline", "read");
	assert.ok(outlined.details?.summary && outlined.text.length > 1000 && !outlined.text.includes(body),
		"Native read did not emit an outline large enough to exercise the pass-through gate");
	const bash = result(baseline.events, "smoke_bash", "bash").text;
	assert.match(bash, /^shell row 001 /);
	assert.match(bash, /^shell row 072 /m);
	const failed = result(baseline.events, "smoke_bash_failed", "bash", true);
	assert.ok(failed.details?.exitCode === 1 && failed.text.includes("failed shell row 072"),
		"The failed shell fixture must execute and emit a real failing status and large body");
	const minimized = result(baseline.events, "smoke_bash_minimized", "bash");
	assert.ok(minimized.details?.meta?.minimized && minimized.text.length > 3200 && minimized.text.includes("local://"),
		"Native bash did not emit a minimized result large enough to exercise the pass-through gate");
	const artifact = result(baseline.events, "smoke_bash_artifact", "bash");
	assert.ok(artifact.details?.meta?.truncation && artifact.text.includes("local://") && !artifact.details.meta.minimized,
		"Native bash did not spill the large result to an artifact independently of minimization");
	const oversized = result(baseline.events, "smoke_bash_oversized", "bash").text;
	assert.ok(oversized === `oversized-shell-line-${"0".repeat(5000)}\n`, "Native bash clipped the oversized line before Spotlight saw it");

	const shaped = run("shaped");
	assert.ok(shaped, "OMP executable disappeared after the baseline run");
	assertProbe(shaped.events, shaped.spillDir);
	const grep = result(shaped.events, "smoke_grep", "grep").text;
	assert.match(grep, chain, "Spotlight dropped the match or one of its native directory headings");
	assertRecovery(shaped.events, shaped.spillDir, "smoke_grep", original, grep);
	const glob = result(shaped.events, "smoke_glob", "glob").text;
	assert.match(glob, /item019-/);
	assertRecovery(shaped.events, shaped.spillDir, "smoke_glob", result(baseline.events, "smoke_glob", "glob").text, glob);
	const shapedRead = result(shaped.events, "smoke_source", "read").text;
	assert.ok(shapedRead.includes(rare), "Spotlight dropped the requested source declaration");
	assertRecovery(shaped.events, shaped.spillDir, "smoke_source", whole, shapedRead);
	const nativeBash = new Map<string, string>(readFileSync(shaped.capture, "utf8").trimEnd().split("\n").map(line => JSON.parse(line)));
	const originalBash = nativeBash.get("smoke_bash");
	assert.ok(originalBash && /^shell row 072 /m.test(originalBash), "The shaped run did not execute the large shell fixture");
	assertRecovery(shaped.events, shaped.spillDir, "smoke_bash", originalBash, result(shaped.events, "smoke_bash", "bash").text);
	assert.ok(result(shaped.events, "smoke_outline", "read").text === outlined.text, "Spotlight changed the native read outline");
	for (const [id] of bashCases) {
		if (id === "smoke_bash") continue;
		const { text, details } = result(shaped.events, id, "bash", id === "smoke_bash_failed");
		assert.ok(text === nativeBash.get(id), `Spotlight changed ${id}`);
		if (id === "smoke_bash_failed") assert.equal(details?.exitCode, 1);
		if (id === "smoke_bash_minimized") assert.ok(details?.meta?.minimized);
		if (id === "smoke_bash_artifact") assert.ok(details?.meta?.truncation && !details.meta.minimized);
	}

	const restricted = run("restricted");
	assert.ok(restricted, "OMP executable disappeared before the restricted run");
	assertProbe(restricted.events, restricted.spillDir, true);
	assert.deepEqual(results(restricted.events).map(reply => reply.toolCallId), ["smoke_probe", "smoke_grep"],
		"The model must proceed to grep without retrying or bypassing a denied recovery check");
	assert.ok(result(restricted.events, "smoke_grep", "grep").text === original, "Spotlight cut grep despite denied recovery access");
});
