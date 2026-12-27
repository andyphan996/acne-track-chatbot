import { defineConfig } from 'vite'
import { readdir, readFile } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const ROOT_DIR = path.dirname(fileURLToPath(import.meta.url))
const MEDIAPIPE_WASM_DIR = path.join(ROOT_DIR, 'node_modules/@mediapipe/tasks-vision/wasm')
const MEDIAPIPE_WASM_RE = /^vision_wasm[a-z0-9_.-]*\.(?:js|wasm)$/i
const MEDIAPIPE_URL_PREFIX = '/assets/mediapipe/'

function mediapipeWasmPlugin(isBuild) {
  return {
    name: 'acne-mediapipe-wasm',
    async buildStart() {
      if (!isBuild) return
      const entries = await readdir(MEDIAPIPE_WASM_DIR)
      const files = entries.filter((name) => MEDIAPIPE_WASM_RE.test(name)).sort()
      await Promise.all(
        files.map(async (name) => {
          this.emitFile({
            type: 'asset',
            fileName: `assets/mediapipe/${name}`,
            source: await readFile(path.join(MEDIAPIPE_WASM_DIR, name)),
          })
        }),
      )
    },
    configureServer(server) {
      server.middlewares.use(async (req, res, next) => {
        const rawUrl = req.url?.split('?')[0] || ''
        if (!rawUrl.startsWith(MEDIAPIPE_URL_PREFIX)) return next()
        const name = rawUrl.slice(MEDIAPIPE_URL_PREFIX.length)
        if (!MEDIAPIPE_WASM_RE.test(name)) return next()
        try {
          const data = await readFile(path.join(MEDIAPIPE_WASM_DIR, name))
          res.setHeader(
            'Content-Type',
            name.endsWith('.wasm') ? 'application/wasm' : 'application/javascript; charset=utf-8',
          )
          res.setHeader('Cache-Control', 'public, max-age=86400')
          res.end(data)
        } catch {
          next()
        }
      })
    },
  }
}

export default defineConfig(async ({ command }) => {
  let guide = '/guide.png'
  const isBuild = command === 'build'
  const plugins = [mediapipeWasmPlugin(isBuild)]
  if (isBuild) {
    const { default: sharp } = await import('sharp')
    const source = await sharp('public/guide.png').webp({ quality: 88 }).toBuffer()
    const fileName =
      'assets/guide-' + createHash('sha256').update(source).digest('hex').slice(0, 12) + '.webp'
    guide = '/' + fileName
    plugins.push({
      name: 'acne-guide',
      async buildStart() {
        this.emitFile({ type: 'asset', fileName, source })
        for (const name of ['mark.svg', 'report-print.js'])
          this.emitFile({ type: 'asset', fileName: name, source: await readFile('public/' + name) })
      },
    })
  }
  return {
    plugins,
    build: { copyPublicDir: false, assetsInlineLimit: 0 },
    define: { __GUIDE_URL__: JSON.stringify(guide) },
    server: {
      proxy: { '^/(api|dialogue|tracking|vision)(/|$)': 'http://127.0.0.1:8000' },
    },
  }
})
