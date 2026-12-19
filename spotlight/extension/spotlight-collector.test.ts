import assert from "node:assert/strict";
import { chmodSync, existsSync, mkdtempSync, readFileSync, realpathSync, rmSync, statSync, writeFileSync, writeSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test, type TestContext } from "node:test";
import { zstdCompressSync } from "node:zlib";
import { startCollector } from "./spotlight-collector";

const input = {
	model: "whiskers-latest", state: { task: "private-task", said: "private-chat", commands: ["private-command"] },
	source: "fixture.ts", thinking: "med", items: ["same", "same", "third\nfourth"],
	questions: { line: { probe: "Most important" }, next: { probe: "Next edit" } },
};
const output = { model: "whiskers-1.0.0", answers: { line: { scores: [0.80123001, 1, 0] }, next: { scores: [1, 0.07, 0.8] } }, usage: { input_tokens: 41 } };
const headers = { authorization: "Bearer synthetic-only", "content-type": "application/json", "x-session-id": "private-session", "x-stencil-client": "test", cookie: "secret-cookie" };
function fixture(t: TestContext) {
	const dir = realpathSync(mkdtempSync(join(tmpdir(), "collector-")));
	chmodSync(dir, 0o700);
	const file = join(dir, "test.jsonl");
	t.after(() => rmSync(dir, { recursive: true, force: true }));
	return { dir, file, rows: () => existsSync(file) ? readFileSync(file, "utf8").split("\n").filter(Boolean).map(line => JSON.parse(line)) : [] };
}

test("forwards exact plain and zstd bytes, captures ordered duplicate labels and no private state or headers", async t => {
	const { file, rows } = fixture(t);
	const large = { ...input, items: [...input.items.slice(0, 2), "payload ".repeat(130000)] };
	const bodies = [Buffer.from(JSON.stringify(input)), zstdCompressSync(Buffer.from(JSON.stringify(large)))];
	const wireReply = JSON.stringify(output, null, 2);
	let calls = 0;
	const server = startCollector({ file, port: 0, transport: async (url, init) => {
		assert.equal(String(url), "https://cloud.stencil.so/v1/spotlight");
		assert.equal(init?.redirect, "manual");
		const h = new Headers(init?.headers);
		assert.equal(h.get("authorization"), headers.authorization);
		assert.equal(h.get("x-session-id"), headers["x-session-id"]);
		assert.equal(h.get("x-stencil-client"), "test");
		assert.equal(h.get("cookie"), null);
		assert.equal(h.get("content-encoding"), calls ? "zstd" : null);
		assert.ok(Buffer.from(init?.body as Uint8Array).equals(bodies[calls++]));
		return new Response(wireReply, { headers: { "x-request-id": `id-${calls}`, "stencil-cost-usd": "0.001" } });
	} });
	t.after(() => server.close());
	assert.equal(new URL(server.url).hostname, "127.0.0.1");
	for (const [i, body] of bodies.entries()) {
		const res = await fetch(server.url, { method: "POST", headers: i ? { ...headers, "content-encoding": "zstd" } : headers, body });
		assert.equal(await res.text(), wireReply);
		assert.equal(res.headers.get("stencil-cost-usd"), "0.001");
	}
	const records = rows();
	assert.equal(records.length, 2);
	for (const [i, row] of records.entries()) {
		assert.deepEqual(row.request.items, i ? large.items : input.items);
		assert.deepEqual(row.request.questions, input.questions);
		assert.deepEqual(row.reply, output);
		assert.equal(row.requestId, `id-${i+1}`);
		assert.ok(row.ms >= 0 && row.sessionId);
	}
	assert.equal(records[0].sessionId, records[1].sessionId);
	assert.doesNotMatch(readFileSync(file, "utf8"), /private-|synthetic-only|cookie|authorization|"state"/);
	if (process.platform !== "win32") assert.equal(statSync(file).mode & 0o777, 0o600);
});

test("GET access checks and error responses pass through; redirects, partial labels and malformed payloads never become examples", async t => {
	const { file, rows } = fixture(t);
	let status = 200, body = "access";
	const server = startCollector({ file, port: 0, transport: async (_url, init) => {
		assert.equal(init?.method, body === "access" ? "GET" : "POST");
		return new Response(body, { status, headers: { "retry-after": "120", location: "https://invalid.example/" } });
	} });
	t.after(() => server.close());
	assert.equal(await (await fetch(server.url, { headers })).text(), "access");
	const send = (payload = JSON.stringify(input)) => fetch(server.url, { method: "POST", headers, body: payload, redirect: "manual" });
	body = JSON.stringify(output);
	for (status of [302, 402, 403, 429, 503]) {
		const response = await send();
		assert.equal(response.status, status);
		assert.equal(response.headers.get("retry-after"), "120");
		assert.equal(response.headers.get("location"), null);
		assert.equal(await response.text(), body);
	}
	status = 200;
	for (body of ["not JSON", "{}", ...[[1], [1, 0, 2], [0, null, 1], [1, -1, 0]].map(scores => JSON.stringify({ ...output, answers: { ...output.answers, next: { scores } } }))]) {
		assert.equal(await (await send()).text(), body);
	}
	body = JSON.stringify(output);
	for (const invalid of ["{", JSON.stringify({ ...input, items: [1,2,3] }), JSON.stringify({ ...input, questions: {} })]) assert.equal(await (await send(invalid)).text(), body);
	assert.deepEqual(rows(), []);
});

test("state requires opt-in; a storage failure cannot corrupt or overwrite an earlier capture", async t => {
	const { file, dir, rows } = fixture(t);
	const transport = async () => Response.json(output);
	const server = startCollector({ file, includeState: true, port: 0, transport });
	const request = { method: "POST", body: JSON.stringify(input), headers };
	try {
		assert.deepEqual(await (await fetch(server.url, request)).json(), output);
		assert.deepEqual(rows()[0].request.state, input.state);
	} finally { await server.close(); }
	assert.throws(() => startCollector({ file, port: 0, transport }));
	assert.equal(rows().length, 1);
	const blocked = join(dir, "cannot-write.jsonl");
	writeFileSync(blocked, "do not overwrite");
	assert.throws(() => startCollector({ file: blocked, port: 0, transport }));
	assert.equal(readFileSync(blocked, "utf8"), "do not overwrite");
});

test("partial writes roll back only the incomplete row; subsequent requests still reach the upstream", async t => {
	const { file, rows } = fixture(t);
	let writes = 0, calls = 0;
	const server = startCollector({ file, port: 0, transport: async () => {
		calls++;
		return Response.json(output, { headers: { "x-request-id": `request-${calls}` } });
	}, write(fd, data) {
		writes++;
		return writeSync(fd, writes === 1 ? data : data.slice(0, 30));
	} });
	t.after(() => server.close());
	for (let n = 1; n <= 3; n++) {
		const response = await fetch(server.url, { method: "POST", headers, body: JSON.stringify(input) });
		assert.equal(response.headers.get("x-request-id"), `request-${n}`);
		assert.deepEqual(await response.json(), output);
	}
	assert.equal(writes, 2);
	assert.deepEqual(rows().map(row => row.requestId), ["request-1"]);
});

test("concurrent requests keep their own reply, session and request id, and reflected credentials are skipped", async t => {
	const { file, rows } = fixture(t);
	const server = startCollector({ file, port: 0, transport: async (_, init) => {
		const id = new Headers(init?.headers).get("x-session-id")!;
		return Response.json({ ...output, usage: { input_tokens: Number(id) } }, { headers: { "x-request-id": `req-${id}` } });
	} });
	t.after(() => server.close());
	await Promise.all([1, 2, 3].map(async n => {
		const source = n === 3 ? headers.authorization : `source-${n}`;
		const res = await fetch(server.url, { method: "POST", headers: { ...headers, "x-session-id": String(n) }, body: JSON.stringify({ ...input, source }) });
		assert.equal(res.status, 200);
		await res.text();
	}));
	const stored = rows();
	assert.equal(stored.length, 2);
	assert.notEqual(stored[0].sessionId, stored[1].sessionId);
	for (const row of stored) {
		assert.equal(row.requestId, `req-${row.reply.usage.input_tokens}`);
		assert.equal(row.request.source, `source-${row.reply.usage.input_tokens}`);
	}
});

test("wrong route, browser origin or missing authorization never reach upstream; transport failure stays generic", async t => {
	const { file, rows } = fixture(t);
	let calls = 0;
	const server = startCollector({ file, port: 0, transport: async () => { calls++; throw Error("private-error"); } });
	t.after(() => server.close());
	assert.equal((await fetch(server.url + "/other", { headers })).status, 404);
	assert.equal((await fetch(server.url, { method: "PUT", headers })).status, 405);
	assert.equal((await fetch(server.url)).status, 401);
	assert.equal((await fetch(server.url, { headers: { ...headers, origin: "https://example.org" } })).status, 403);
	assert.equal(calls, 0);
	const result = await fetch(server.url, { headers });
	assert.equal(result.status, 502); assert.doesNotMatch(await result.text(), /private-error/);
	assert.equal(calls, 1); assert.deepEqual(rows(), []);
});
