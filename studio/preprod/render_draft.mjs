// Render the three.js drafts of a piece to PNGs, one per camera in blockout.json.
// usage: node studio/preprod/render_draft.mjs <piece> [outdir]
// Needs Playwright with Chromium (preinstalled in the cloud container; elsewhere
// `npm i playwright && npx playwright install chromium`).
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { chromium } = require('playwright');
const here = path.dirname(fileURLToPath(import.meta.url));
const repo = path.resolve(here, '..', '..');
const piece = process.argv[2];
if (!piece) { console.error('usage: render_draft.mjs <piece> [outdir]'); process.exit(2); }
const outdir = path.resolve(process.argv[3] || path.join(repo, 'studio', 'out', piece, 'draft'));
fs.mkdirSync(outdir, { recursive: true });
const spec = JSON.parse(fs.readFileSync(path.join(repo, 'studio', 'pieces', piece, 'blockout.json'), 'utf8'));
const [W, H] = spec.draft_size || [768, 576];

const types = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json' };
const server = http.createServer((req, res) => {
  const p = path.join(repo, decodeURIComponent(new URL(req.url, 'http://x').pathname));
  if (!p.startsWith(repo) || !fs.existsSync(p)) { res.writeHead(404); return res.end(); }
  res.writeHead(200, { 'content-type': types[path.extname(p)] || 'application/octet-stream' });
  fs.createReadStream(p).pipe(res);
}).listen(0);
const port = server.address().port;

const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
const page = await browser.newPage({ viewport: { width: W, height: H } });
page.on('console', (m) => { if (m.type() !== 'log') console.log('[page]', m.text()); });
for (const cam of Object.keys(spec.cameras)) {
  await page.goto(`http://127.0.0.1:${port}/studio/preprod/draft.html?piece=${piece}&cam=${cam}&w=${W}&h=${H}`);
  await page.waitForFunction(() => window.__DRAFT_DONE === true, null, { timeout: 30000 });
  const f = path.join(outdir, `${cam}.png`);
  await page.locator('canvas').screenshot({ path: f });
  console.log('wrote', f);
}
await browser.close();
server.close();
