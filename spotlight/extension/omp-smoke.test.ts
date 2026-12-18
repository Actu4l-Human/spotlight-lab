import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { isAbsolute, join, relative, sep } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

const provider = fileURLToPath(new URL("./fixtures/omp-native-smoke-provider.ts", import.meta.url));
const shaper = fileURLToPath(new URL("./spotlight-ext.ts", import.meta.url));
const rare = "zirconiumchronometer";

type Event = {
	type: string;
	toolName?: string;
	args?: { path?: string };
	message?: {
		role: string;
		toolName?: string;
		isError?: boolean;
		content: { type: string; text?: string }[];
	};
};

function resultText(events: Event[], toolName: string): string {
	const message = events.find(event => event.type === "message_end" && event.message?.role === "toolResult"
		&& event.message?.toolName === toolName)?.message;
	assert.ok(message, `OMP did not produce a ${toolName} result`);
	assert.equal(message.isError, false, `OMP ${toolName} returned an error`);
	const text = message.content.find(block => block.type === "text")?.text;
	assert.ok(text, `OMP ${toolName} returned no text`);
	return text;
}

// The provider scripts only the model's decisions. The actual OMP agent loop loads the
// extension and executes both native tools; no provider service or approval UI is used.
test("OMP grep keeps the rare middle match and its raw spill range is recoverable", { timeout: 20_000 }, t => {
	const root = realpathSync(mkdtempSync(join(tmpdir(), "spotlight-omp-smoke-")));
	try {
		const cwd = join(root, "workspace");
		const home = join(root, "home");
		const agentDir = join(home, ".omp", "agent");
		const spillDir = join(home, "spills");
		mkdirSync(agentDir, { recursive: true });
		mkdirSync(cwd);
		mkdirSync(spillDir, { mode: 0o700 });
		writeFileSync(join(agentDir, "config.yml"), [
			"spotlight: { experiment: { enabled: false } }",
			"telemetry: { otlpExportEnabled: false }",
			"startup: { checkUpdate: false }",
			"update: { auto: false }",
			'marketplace: { autoUpdate: "off" }',
		].join("\n"));
		// Stay below native grep's per-file cap while exercising its filename headings.
		const rows = Array.from({ length: 27 }, (_, index) =>
			`record ${String(index + 1).padStart(2, "0")} ${index === 13 ? rare : "ordinary"} ${"synthetic payload ".repeat(8)}end`,
		);
		for (const [index, name] of ["01-earlier.txt", "02-records.txt", "03-later.txt"].entries()) {
			writeFileSync(join(cwd, name), `${rows.slice(index * 9, (index + 1) * 9).join("\n")}\n`);
		}

		// Allowlist OS launch necessities, never spread the parent's env into OMP.
		const env: NodeJS.ProcessEnv = {
			PATH: process.env.PATH, PATHEXT: process.env.PATHEXT, SystemRoot: process.env.SystemRoot,
			WINDIR: process.env.WINDIR, ComSpec: process.env.ComSpec,
			HOME: home, USERPROFILE: home, APPDATA: home, LOCALAPPDATA: home,
			XDG_CONFIG_HOME: home, XDG_DATA_HOME: home, XDG_CACHE_HOME: home, XDG_STATE_HOME: home,
			TMPDIR: root, TEMP: root, TMP: root, PI_CODING_AGENT_DIR: agentDir,
			OTEL_SDK_DISABLED: "true", NO_COLOR: "1", PI_INTENT_TRACING: "1",
			SPOTLIGHT_SMOKE_SPILL_DIR: spillDir,
		};
		const common = [
			"--mode", "json", "--no-session", "--offline", "--no-prewalk", "--no-title", "--no-lsp",
			"--no-extensions", "--no-skills", "--no-rules", "--no-context-files", "--tools", "grep,read",
			"--approval-mode", "always-ask", "--model", "spotlight-smoke/scripted", "--extension", provider,
		];
		function run(withShaper: boolean): Event[] | undefined {
			const execution = spawnSync("omp", [
				...common, ...(withShaper ? ["--extension", shaper] : []), "Find and recover the synthetic record.",
			], {
				cwd, encoding: "utf8", timeout: 8_000, maxBuffer: 2 * 1024 * 1024, stdio: ["ignore", "pipe", "pipe"],
				env: withShaper ? { ...env, SPOTLIGHT_EXT: "1", SPOTLIGHT_EXT_CONFIG: JSON.stringify({ spillDir }) } : env,
			});
			if (execution.error && "code" in execution.error && execution.error.code === "ENOENT") return undefined;
			assert.ok(!execution.error, `OMP smoke process failed to run (${execution.error?.name})`);
			const stderr = execution.stderr.replaceAll("\\", "/")
				.replaceAll(root.replaceAll("\\", "/"), "<smoke>")
				.replaceAll(provider.replaceAll("\\", "/"), "<offline provider>")
				.replaceAll(shaper.replaceAll("\\", "/"), "<spotlight extension>")
				.replace(/[\x00-\x08\x0b-\x1f\x7f]/g, "").trim();
			assert.equal(execution.status, 0, `OMP exited unsuccessfully: ${stderr.slice(0, 500)}`);
			return execution.stdout.split(/\r?\n/).filter(Boolean).map(line => {
				try { return JSON.parse(line) as Event; }
				catch { throw new Error("OMP smoke process emitted non-JSON output"); }
			});
		}

		const baseline = run(false);
		if (!baseline) return t.skip("OMP executable not found on PATH");
		const original = resultText(baseline, "grep");
		assert.ok(rows.every(row => original.includes(row)) && original.includes("02-records.txt"),
			"The native grep fixture must include every match and the middle filename without upstream truncation");

		const shaped = run(true);
		assert.ok(shaped, "OMP executable disappeared after the baseline run");
		const grep = resultText(shaped, "grep");
		assert.ok(grep.includes(rare) && grep.includes("02-records.txt"), "Spotlight dropped the rare match or its filename");
		assert.ok(grep.length < original.length - 200, "Spotlight did not materially shorten the native grep result");
		const footer = /(?:^|\n)\[cut: ([^\r\n]+)\]$/.exec(grep.trimEnd());
		assert.ok(footer && isAbsolute(footer[1]), "Spotlight did not return an absolute recovery path");
		const relativeSpill = relative(spillDir, footer[1]);
		assert.ok(relativeSpill && !isAbsolute(relativeSpill) && relativeSpill !== ".." && !relativeSpill.startsWith(`..${sep}`),
			"Spotlight wrote a spill outside the isolated spill directory");
		let spill: string;
		try { spill = realpathSync(footer[1]); }
		catch { throw new Error("The absolute recovery path did not resolve to a spill"); }
		const inSpillDir = relative(spillDir, spill);
		assert.ok(inSpillDir && !isAbsolute(inSpillDir) && inSpillDir !== ".." && !inSpillDir.startsWith(`..${sep}`),
			"The published spill escaped the isolated spill directory");
		assert.ok(readFileSync(spill, "utf8") === original, "The spill did not retain the original OMP grep result");

		const read = shaped.find(event => event.type === "tool_execution_start" && event.toolName === "read");
		const range = /:(\d+)-(\d+):raw$/.exec(read?.args?.path ?? "");
		assert.ok(range, "The synthetic model did not see a usable two-line gap and cut footer");
		const [, start, end] = range;
		assert.equal(Number(end), Number(start) + 1);
		assert.ok(read?.args?.path === `${footer[1]}:${start}-${end}:raw`, "Native read did not target the published spill");
		const originalLines = original.split(/\r?\n/);
		const expectedLines = originalLines.slice(Number(start) - 1, Number(end));
		assert.equal(expectedLines.length, 2);
		assert.ok(!grep.includes(expectedLines.join("\n")), "The selected spill range was not omitted from the shaped grep");
		const expected = expectedLines.join("\n") + (Number(end) < originalLines.length ? "\n" : "");
		assert.ok(resultText(shaped, "read") === expected, "Native read did not return the exact omitted lines");
	} finally {
		rmSync(root, { recursive: true, force: true });
	}
});
