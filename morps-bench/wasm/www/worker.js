// One cell in a dedicated worker with a module of its own, as the command
// runs one in a process: the rayon pool's threads block on Atomics.wait,
// which the main thread may not. The key directory is the one the command
// keeps, which serve.py serves under keys/ (README.md).
self.onmessage = async (e) => {
  const { cell } = e.data;
  const [name, threads] = cell.split("\t");
  try {
    const m = await import("./pkg/morps_bench_wasm.js");
    const wasm = await m.default();
    await m.initThreadPool(Number(threads));
    const r = await fetch(`keys/${name}.keys`);
    if (!r.ok) throw new Error(`no key directory for ${name}: run the command's bench of it once`);
    const out = m.cell(cell, new Uint8Array(await r.arrayBuffer()));
    self.postMessage({ out, memory: wasm.memory.buffer.byteLength });
  } catch (err) {
    self.postMessage({ error: String(err) });
  }
};
