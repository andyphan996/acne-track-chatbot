import { defineConfig } from 'vite'
import { readFile } from 'node:fs/promises'
import { createHash } from 'node:crypto'

export default defineConfig(async ({ command }) => {
  let guide = '/guide.png'
  const plugins = []
  if (command === 'build') {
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
    build: { copyPublicDir: false },
    define: { __GUIDE_URL__: JSON.stringify(guide) },
    server: {
      proxy: { '^/(api|dialogue|tracking|vision)(/|$)': 'http://127.0.0.1:8000' },
    },
  }
})
