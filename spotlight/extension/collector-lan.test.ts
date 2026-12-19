import assert from "node:assert/strict";
import { testTLS } from "./fixtures/test-tls";
import { mkdtempSync, readFileSync, realpathSync, rmSync } from "node:fs";
import { request } from "node:https";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { startCollector } from "./spotlight-collector";

test("direct TLS verifies the certificate, peer IP and observer token for both datasets", async t => {
	const dir = realpathSync(mkdtempSync(join(tmpdir(), "collector-lan-")));
	t.after(() => rmSync(dir, { recursive: true, force: true }));
	const lan = testTLS(dir);
	if (!lan) return t.skip("OpenSSL unavailable");
	const { cert, key } = lan;
	const token = "synthetic-observation-secret-for-test";
	const row = { version: 1, at: 1, callId: "a".repeat(32), sessionId: "b".repeat(32), tool: "read", status: "untraced" };
	const send = (url: string, data: object, bearer: string, trust = true) => new Promise<number>((resolve, reject) => {
		const body = JSON.stringify(data);
		const req = request(url, { method: "POST", agent: false, ca: trust ? readFileSync(cert) : undefined, headers: {
			"content-type": "application/json", "content-length": Buffer.byteLength(body), authorization: `Bearer ${bearer}`, "x-forwarded-for": "192.168.1.10",
		} }, response => { response.resume(); resolve(response.statusCode!); });
		req.on("error", reject); req.end(body);
	});
	for (const client of ["192.168.1.10", "127.0.0.1"]) {
		const file = join(dir, `${client}.jsonl`), obs = join(dir, `obs-${client}.jsonl`);
		const server = startCollector({ file, port: 0, lan: { host: "127.0.0.1", client, cert, key }, observer: { file: obs, token },
			transport: async () => Response.json({ model: "fixture", answers: { line: { scores: [0.75] } } }) });
		try {
			const url = new URL("/v1/observations", server.url).href;
			assert.ok(url.startsWith("https://"));
			if (client !== "127.0.0.1") {
				assert.equal(await send(url, row, token), 403);
				assert.equal(await send(server.url, row, "synthetic"), 403);
				continue;
			}
			await assert.rejects(send(url, row, token, false));
			assert.equal(await send(url, row, "wrong"), 401);
			assert.equal(await send(url, row, token), 204);
			assert.deepEqual(JSON.parse(readFileSync(obs, "utf8")), row);
			assert.equal(await send(server.url, { model: "fixture", source: "read", items: ["line"], questions: { line: { probe: "important" } } }, "synthetic"), 200);
			assert.deepEqual(JSON.parse(readFileSync(file, "utf8")).reply.answers.line.scores, [0.75]);
		} finally { await server.close(); }
	}
	for (const host of ["0.0.0.0", "8.8.8.8", "localhost"]) {
		assert.throws(() => startCollector({ file: join(dir, "invalid.jsonl"), lan: { host, client: "192.168.1.10", cert, key } }), /private IPv4/);
	}
});
