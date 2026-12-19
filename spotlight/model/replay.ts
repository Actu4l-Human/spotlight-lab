import { selectWindow } from '../extension/window';
import { createInterface } from 'node:readline';

const footer = `[cut: C:\\Users\\local\\.omp\\spotlight-spills\\${'s'.repeat(22)}\\${'f'.repeat(22)}.txt]`;
for await (const line of createInterface({ input: process.stdin })) {
	const { items, tool, budget, intent, orders, lineCap = 400 } = JSON.parse(line);
	const sizes: Record<string, number> = {};
	const text = items.join('\n');
	const starts: number[] = [];
	let next = 1;
	for (const item of items) {
		starts.push(next);
		next += item.split('\n').length;
	}
	starts.push(next);
	const results: Record<string, number[]> = {};
	for (const [name, order] of Object.entries(orders as Record<string, number[]>)) {
		const ranked = name === 'lexical' ? undefined : order.flatMap(i =>
			Array.from({ length: starts[i+1] - starts[i] }, (_, j) => starts[i] + j));
		const cut = selectWindow(text, { tool, budget, intent, footer, singleFile: true,
			lineCap, minSavingChars: 200, order: ranked });
		if (!cut) continue;
		sizes[name] = cut.text.length;
		const shown = new Set<number>();
		for (const [a,b] of cut.retained) for (let i = a; i <= b; i++) shown.add(i);
		for (const i of cut.clipped) shown.delete(i);
		results[name] = orders.teacher.filter((i: number) => {
			for (let j = starts[i]; j < starts[i+1]; j++) if (!shown.has(j)) return false;
			return true;
		});
	}
	console.log(JSON.stringify(process.argv.includes('--sizes') ? Object.fromEntries(
		Object.entries(results).map(([name, indices]) => [name, {indices, chars: sizes[name]}])
	) : results));
}
