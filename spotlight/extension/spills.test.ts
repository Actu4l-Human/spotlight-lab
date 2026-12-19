import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { once } from "node:events";
import {
	existsSync, linkSync, lstatSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, realpathSync, rmSync,
	symlinkSync, unlinkSync, utimesSync, writeFileSync,
} from "node:fs";
import { homedir, tmpdir } from "node:os";
import { basename, dirname, join, relative } from "node:path";
import { createInterface } from "node:readline";
import { test, type TestContext } from "node:test";
import { SpillStore } from "./spills";

function fixture(t: TestContext) {
	const base = mkdtempSync(join(realpathSync.native(process.platform === "win32" ? homedir() : tmpdir()), "spotlight-spill-test-"));
	t.after(() => rmSync(base, { recursive: true, force: true }));
	const cwd = join(base, "workspace");
	mkdirSync(cwd);
	return { base, cwd, dir: join(base, "spills") };
}

function expire(path: string) {
	utimesSync(path, 1, 1);
}

test("reservation writes nothing, publication preserves exact bytes, and close retains recovery", t => {
	const { dir, cwd } = fixture(t);
	const store = new SpillStore({ dir });
	const spill = store.reserve("../untrusted:session", cwd);
	assert.equal(existsSync(dir), false);
	const text = "first\r\nπ \u{1f600}\nlast";
	spill.publish(text);
	assert.equal(basename(spill.path), `${spill.id}.txt`);
	assert.equal(lstatSync(spill.path).isFile(), true);
	if (process.getuid) assert.equal(lstatSync(spill.path).mode & 0o077, 0);
	store.close();
	assert.deepEqual(readFileSync(spill.path), Buffer.from(text));
});

test("publication cannot overwrite a destination or leave a temporary copy after failure", t => {
	const { dir, cwd } = fixture(t);
	const store = new SpillStore({ dir });
	t.after(() => store.close());
	store.reserve("session", cwd).publish("already stored");
	const spill = store.reserve("session", cwd);
	writeFileSync(spill.path, "keep this", { flag: "wx", mode: 0o600 });
	const entries = readdirSync(dirname(spill.path));
	assert.throws(() => spill.publish("would overwrite"));
	assert.equal(readFileSync(spill.path, "utf8"), "keep this");
	assert.deepEqual(readdirSync(dirname(spill.path)), entries);
});

test("unsafe destinations cannot write into a workspace, checkout, or alias", t => {
	const { base, dir, cwd } = fixture(t);
	const workspaceDir = join(cwd, "spills");
	const checkout = join(base, "other-checkout");
	const checkoutDir = join(checkout, "spills");
	mkdirSync(checkout);
	writeFileSync(join(checkout, ".git"), "gitdir: linked-worktree\n");
	mkdirSync(dir, { mode: 0o700 });
	const alias = join(base, "alias");
	symlinkSync(dir, alias, "junction");
	for (const target of [workspaceDir, checkoutDir, alias, join(alias, "nested", "spills"), base]) {
		const store = new SpillStore({ dir: target });
		assert.throws(() => store.reserve("session", cwd).publish("do not write"));
		store.close();
	}
	assert.equal(existsSync(workspaceDir), false);
	assert.equal(existsSync(checkoutDir), false);
	assert.deepEqual(readdirSync(dir), []);
});

test("unusable root and lossy encoding cannot publish a recovery path", t => {
	const { base, dir, cwd } = fixture(t);
	const file = join(base, "file");
	writeFileSync(file, "keep");
	const blocked = new SpillStore({ dir: file });
	assert.throws(() => blocked.reserve("session", cwd).publish("do not write"));
	assert.equal(readFileSync(file, "utf8"), "keep");
	const store = new SpillStore({ dir });
	const spill = store.reserve("session", cwd);
	assert.throws(() => spill.publish("unpaired \ud800"));
	assert.equal(existsSync(spill.path), false);
});

test("quota counts UTF-8 bytes and prunes expired inactive spills only", t => {
	const { base, dir, cwd } = fixture(t);
	const store = new SpillStore({ dir, maxBytes: 4, maxAgeMs: 60_000 });
	const spill = store.reserve("first", cwd);
	spill.publish("éé");
	const foreign = join(dirname(spill.path), "notes.txt");
	writeFileSync(foreign, "not managed", { mode: 0o600 });
	expire(foreign);
	const unownedDir = join(dir, "a".repeat(64));
	mkdirSync(unownedDir, { mode: 0o755 });
	const unowned = join(unownedDir, basename(spill.path));
	writeFileSync(unowned, "not owned", { mode: 0o600 });
	expire(unowned);
	const other = new SpillStore({ dir, maxBytes: 4, maxAgeMs: 60_000 });
	t.after(() => { store.close(); other.close(); });
	const next = other.reserve("second", cwd);
	assert.throws(() => next.publish("x"));
	expire(spill.path);
	assert.throws(() => next.publish("x"));
	assert.equal(readFileSync(spill.path, "utf8"), "éé");
	store.close();
	const linked = join(base, "linked.txt");
	linkSync(spill.path, linked);
	assert.throws(() => next.publish("x"));
	unlinkSync(linked);
	next.publish("x");
	assert.equal(existsSync(spill.path), false);
	assert.equal(readFileSync(next.path, "utf8"), "x");
	assert.equal(readFileSync(foreign, "utf8"), "not managed");
	assert.equal(readFileSync(unowned, "utf8"), "not owned");
});

test("resuming existing history protects it without creating a store for absent history", t => {
	const { dir, cwd } = fixture(t);
	const resumed = new SpillStore({ dir });
	const writer = new SpillStore({ dir, maxBytes: 4, maxAgeMs: 60_000 });
	t.after(() => { resumed.close(); writer.close(); });
	resumed.resume("old", cwd);
	assert.equal(existsSync(dir), false);
	const initial = new SpillStore({ dir });
	const history = initial.reserve("old", cwd);
	history.publish("held");
	initial.close();
	expire(history.path);
	resumed.resume("old", cwd);
	const next = writer.reserve("new", cwd);
	assert.throws(() => next.publish("x"));
	assert.equal(readFileSync(history.path, "utf8"), "held");
	resumed.close();
	next.publish("x");
	assert.equal(existsSync(history.path), false);
});

test("upgraded sessions protect legacy spills and retain their original quota accounting", t => {
	const { dir, cwd } = fixture(t);
	const old = join(dir, createHash("sha256").update("old", "utf16le").digest("hex"));
	mkdirSync(old, { recursive: true, mode: 0o700 });
	writeFileSync(join(old, ".spotlight-session-v1"), "", { mode: 0o600 });
	const path = join(old, "724e3033-6d55-4c34-b459-dd84c501d352.txt");
	writeFileSync(path, "held", { mode: 0o600 });
	expire(path);
	const reader = new SpillStore({ dir });
	const writer = new SpillStore({ dir, maxBytes: 4, maxAgeMs: 60000 });
	t.after(() => { reader.close(); writer.close(); });
	reader.resume("old", cwd);
	assert.throws(() => writer.reserve("new", cwd).publish("x"));
	assert.equal(readFileSync(path, "utf8"), "held");
	reader.close();
	writer.reserve("new", cwd).publish("x");
	assert.equal(existsSync(path), false);
});

test("another process protects active history and a dead owner cannot pin it forever", { timeout: 10_000 }, async t => {
	const { dir, cwd } = fixture(t);
	const source = `
		import { SpillStore } from ${JSON.stringify(new URL("./spills.ts", import.meta.url).href)};
		import { utimesSync } from "node:fs";
		const store = new SpillStore({dir: ${JSON.stringify(dir)}});
		const spill = store.reserve("child", ${JSON.stringify(cwd)});
		spill.publish("held");
		utimesSync(spill.path, 1, 1);
		console.log(spill.path);
		process.stdin.resume();
	`;
	const child = spawn(process.execPath, ["-e", source], { stdio: ["pipe", "pipe", "inherit"], timeout: 8_000 });
	const exited = once(child, "close");
	t.after(async () => { child.stdin.end(); await exited; });
	const lines = createInterface({ input: child.stdout });
	const { value: held } = await lines[Symbol.asyncIterator]().next();
	assert.ok(held, "child must publish its spill");
	lines.close();
	const store = new SpillStore({ dir, maxBytes: 4, maxAgeMs: 60_000 });
	t.after(() => store.close());
	const next = store.reserve("parent", cwd);
	assert.throws(() => next.publish("x"));
	assert.equal(readFileSync(held, "utf8"), "held");
	child.stdin.end();
	assert.equal((await exited)[0], 0);
	next.publish("x");
	assert.equal(existsSync(held), false);
});

test("a crash after linking a spill does not pin the storage quota", { timeout: 10_000 }, async t => {
	const { dir, cwd } = fixture(t);
	const source = `
		import { SpillStore } from ${JSON.stringify(new URL("./spills.ts", import.meta.url).href)};
		import { linkSync, utimesSync } from "node:fs";
		import { dirname, join } from "node:path";
		const store = new SpillStore({dir: ${JSON.stringify(dir)}});
		const spill = store.reserve("crashed", ${JSON.stringify(cwd)});
		spill.publish("held");
		const pending = join(dirname(spill.path), '.pending-' + process.pid + '-' + spill.id);
		linkSync(spill.path, pending);
		utimesSync(pending, 1, 1);
		console.log(spill.path);
	`;
	const child = spawn(process.execPath, ["-e", source], { stdio: ["ignore", "pipe", "inherit"], timeout: 8_000 });
	const exited = once(child, "close");
	const lines = createInterface({ input: child.stdout });
	const { value: held } = await lines[Symbol.asyncIterator]().next();
	assert.ok(held, "child must publish its spill");
	lines.close();
	assert.equal((await exited)[0], 0);
	const store = new SpillStore({ dir, maxBytes: 4, maxAgeMs: 60_000 });
	t.after(() => store.close());
	const next = store.reserve("next", cwd);
	next.publish("x");
	assert.equal(existsSync(held), false);
	assert.equal(readFileSync(next.path, "utf8"), "x");
});

test("recovery recognizes direct, directory and hard-link aliases without classifying ordinary reads", t => {
	const { base, dir, cwd } = fixture(t);
	const store = new SpillStore({ dir });
	t.after(() => store.close());
	const spill = store.reserve("session", cwd);
	spill.publish("recover me");
	const alias = join(base, "alias");
	symlinkSync(dir, alias, "junction");
	const aliased = join(alias, relative(dir, spill.path));
	const linked = join(cwd, "linked.txt");
	linkSync(spill.path, linked);
	assert.equal(store.isSpill(relative(cwd, spill.path), cwd), true);
	assert.equal(store.isSpill(aliased, cwd), true);
	assert.equal(store.isSpill(linked, cwd), true);
	if (process.platform === "win32") assert.equal(store.isSpill(`\\\\?\\${linked}`, cwd), true);
	const ordinary = join(cwd, "ordinary.txt");
	writeFileSync(ordinary, "ordinary read");
	assert.equal(store.isSpill(ordinary, cwd), false);
	unlinkSync(linked);
	unlinkSync(spill.path);
	assert.equal(store.isSpill(aliased, cwd), true);
});
