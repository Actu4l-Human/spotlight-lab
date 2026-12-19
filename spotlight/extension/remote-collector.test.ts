import assert from "node:assert/strict";
import { chmodSync, existsSync, mkdtempSync, readFileSync, realpathSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test, type TestContext } from "node:test";
import { startCollector } from "./spotlight-collector";

const token = "synthetic-observer-fixture-only-0001";
const row = { version: 1, at: 1234, callId: "c".repeat(32), sessionId: "a".repeat(32), tool: "read", status: "untraced" };
const post = (data: unknown, key = token) => ({
	method: "POST", headers: { authorization: `Bearer ${key}`, "content-type": "application/json" }, body: JSON.stringify(data),
});

function setup(t: TestContext, enabled = true) {
	const dir = realpathSync(mkdtempSync(join(tmpdir(), "spotlight-destination-")));
	chmodSync(dir, 0o700);
	const file = join(dir, "scores.jsonl"), observations = join(dir, "observations.jsonl");
	let calls = 0;
	const server = startCollector({ file, port: 0, observer: enabled ? { token, file: observations } : undefined,
		transport: async () => { calls++; return Response.json({}); } });
	t.after(async () => {
		await server.close();
		rmSync(dir, { recursive: true, force: true });
	});
	return { file, observations, server, url: new URL("/v1/observations", server.url), calls: () => calls };
}

test("observations are authenticated, separate from scores and never relayed to the Stencil service", async t => {
	const { file, observations, url, server, calls } = setup(t);
	assert.equal((await fetch(url, { method: "POST" })).status, 401);
	assert.equal((await fetch(url, post(row, "wrong"))).status, 401);
	assert.equal((await fetch(server.url, post(row))).status, 403);
	assert.equal((await fetch(url, post(row))).status, 204);
	const text = { tool: "grep", at: 123, sessionId: row.sessionId, callId: row.callId, source: "grep doc.txt", args: { path: "doc.txt" }, text: "one\ntwo", lines: 2, intent: "search" };
	assert.equal((await fetch(url, post(text))).status, 204);
	assert.equal(calls(), 0);
	assert.equal(readFileSync(file, "utf8"), "");
	assert.deepEqual(readFileSync(observations, "utf8").trim().split("\n").map(s => JSON.parse(s)), [row, text]);
	const full = { version: 2, at: 42, sessionId: "actual-session", agent: { kind: "sub", id: "sub-id" }, event: { type: "tool_result", toolName: "custom", toolCallId: "raw-call", content: [{ text: "y".repeat(160000) }] } };
	assert.equal((await fetch(url, post(full))).status, 204);
	assert.deepEqual(JSON.parse(readFileSync(observations, "utf8").trim().split("\n").at(-1)!), full);
});

test("invalid or overlarge payloads, unknown fields and a reflected observer token cannot pollute the dataset", async t => {
	const { observations, url, calls } = setup(t);
	for (const bad of [{}, [], { ...row, status: "arbitrary" }, { ...row, arbitrary: true }, { ...row, callId: "foo" }, { ...row, version: 2 }, { ...row, tool: token }, { ...row, spotlight: { request: { task: "private" } } }]) {
		assert.equal((await fetch(url, post(bad))).status, 400);
	}
	assert.equal((await fetch(url, post({ ...row, huge: "x".repeat(200000) }))).status, 400);
	assert.equal(readFileSync(observations, "utf8"), "");
	assert.equal(calls(), 0);
});

test("observer route is opt-in; no trace file or upstream upload by default", async t => {
	const { observations, url, calls } = setup(t, false);
	assert.equal((await fetch(url, post(row))).status, 404);
	assert.equal(existsSync(observations), false);
	assert.equal(calls(), 0);
});
