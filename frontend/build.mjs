// Build: esbuild (React JSX bundle) + Tailwind CSS v4 (programmatic compile, candidates scanned from src/).
// Usage: npm install && npm run build      -> writes dist/
import fs from 'fs';
import path from 'path';
import { fileURLToPath, pathToFileURL } from 'url';
import { createRequire } from 'module';

const here = path.dirname(fileURLToPath(import.meta.url));
const extra = (process.env.NODE_PATH || '').split(path.delimiter).filter(Boolean);
const require = createRequire(path.join(here, 'package.json'));
const resolveFrom = (name) => {
  try { return path.dirname(require.resolve(name + '/package.json')); } catch {}
  for (const p of extra) { const d = path.join(p, name); if (fs.existsSync(d)) return d; }
  throw new Error(`Cannot find ${name}. Run "npm install" in frontend/.`);
};
const esbuild = await import(pathToFileURL(path.join(resolveFrom('esbuild'), 'lib', 'main.js')).href);
const twDir = resolveFrom('tailwindcss');
const { compile } = await import(pathToFileURL(path.join(twDir, 'dist', 'lib.mjs')).href);

const src = path.join(here, 'src');
const dist = path.join(here, 'dist');
fs.mkdirSync(dist, { recursive: true });

function walk(d) { return fs.readdirSync(d, { withFileTypes: true }).flatMap(e => e.isDirectory() ? walk(path.join(d, e.name)) : [path.join(d, e.name)]); }

async function buildCss() {
  const input = fs.readFileSync(path.join(src, 'styles.css'), 'utf8');
  const compiler = await compile(input, {
    base: src,
    loadStylesheet: async (id) => {
      const p = id === 'tailwindcss' ? path.join(twDir, 'index.css') : path.join(twDir, id.replace(/^tailwindcss\//, '') + (id.endsWith('.css') ? '' : '.css'));
      return { path: p, base: path.dirname(p), content: fs.readFileSync(p, 'utf8') };
    },
  });
  const cands = new Set();
  for (const f of [...walk(src).filter(f => /\.(jsx?|html)$/.test(f)), path.join(here, 'index.html')]) {
    for (const m of fs.readFileSync(f, 'utf8').matchAll(/[^\s"'`{}<>()=;,]+/g)) cands.add(m[0]);
  }
  fs.writeFileSync(path.join(dist, 'app.css'), compiler.build([...cands]));
}

const opts = {
  entryPoints: [path.join(src, 'main.jsx')], bundle: true, minify: true, sourcemap: false,
  outfile: path.join(dist, 'app.js'), jsx: 'automatic', loader: { '.js': 'jsx' }, target: ['es2020'],
  nodePaths: extra, define: { 'process.env.NODE_ENV': '"production"' }, logLevel: 'info',
};
await esbuild.build(opts);
await buildCss();
// cache-busting: index.html points at app.js/app.css with a content hash, so browsers always load the latest build
const crypto = await import('crypto');
const v = crypto.createHash('sha1').update(fs.readFileSync(path.join(dist, 'app.js'))).update(fs.readFileSync(path.join(dist, 'app.css'))).digest('hex').slice(0, 10);
fs.writeFileSync(path.join(dist, 'index.html'), fs.readFileSync(path.join(here, 'index.html'), 'utf8')
  .replace('/app.js"', `/app.js?v=${v}"`).replace('/app.css"', `/app.css?v=${v}"`));
console.log('frontend built ->', dist);
if (process.argv.includes('--watch')) {
  const ctx = await esbuild.context(opts); await ctx.watch();
  fs.watch(src, { recursive: true }, () => buildCss().catch(console.error));
}
