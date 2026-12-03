import fs from 'node:fs'
import path from 'node:path'

// Check the generated pages, including the delimiter failure that a TeX parser
// alone cannot catch. Run after `vitepress build docs`.
const failures = []
const dist = path.resolve(process.env.BLOG_DIST || 'docs/.vitepress/dist')
let images = 0
let pages = 0
let formulas = 0
let subtitles = 0
for (const name of fs.readdirSync('docs/posts').filter(n => n.endsWith('.md'))) {
  const source = fs.readFileSync(path.join('docs/posts', name), 'utf8')
  const html = fs.readFileSync(path.join(dist, 'posts', name.replace(/\.md$/, '.html')), 'utf8')
  const prose = source.replace(/```[\s\S]*?```/g, '').replace(/`[^`\n]+`/g, '')
  const display = [...prose.matchAll(/\$\$[\s\S]*?\$\$/g)].length
  const inline = [...prose.replace(/\$\$[\s\S]*?\$\$/g, '').matchAll(/\$[^$\n]+\$/g)].length
  const expected = display + inline
  const actual = [...html.matchAll(/<mjx-container\b/g)].length
  const text = html.replace(/<(script|style|svg|mjx-container|pre|code)\b[^>]*>[\s\S]*?<\/\1>/g, '')
    .replace(/<[^>]*>/g, '')
  if (actual !== expected) failures.push(`${name}: expected ${expected} math nodes, rendered ${actual}`)
  if (/<merror\b|data-mjx-error=/.test(html)) failures.push(`${name}: MathJax error`)
  if (/\*\*|\\(?:frac|operatorname|begin)\b/.test(text)) failures.push(`${name}: exposed formatting or TeX`)
  if (/(?<!\\)\\\(|(?<!\\)\\\[/.test(prose)) failures.push(`${name}: unsupported math delimiter`)
  const expectedSubtitles = [...source.matchAll(/<p class="asb-story-subtitle">/g)].length
  const emphasizedSubtitles = [...html.matchAll(/<p class="asb-story-subtitle"><strong>[^<]+<\/strong><\/p>/g)].length
  if (emphasizedSubtitles !== expectedSubtitles) {
    failures.push(name + ': subtitle must be emphasized in the rendered article header')
  }
  subtitles += emphasizedSubtitles
  const expectedImages = [...source.matchAll(/<img\b[^>]*\bsrc="(\.\.\/public\/[^"]+)"/g)]
    .map(([, src]) => src.slice('../public'.length))
  const renderedImages = [...html.matchAll(/<img\b[^>]*\bsrc="([^"]+)"/g)]
    .map(([, src]) => src)
  for (const src of expectedImages) {
    if (!renderedImages.includes(src) || !fs.existsSync(path.join(dist, src))) {
      failures.push(name + ': image missing from generated page or output: ' + src)
    }
    images++
  }
  if (/<(?:img|a)\b[^>]*(?:src="\.\.\/public\/|href="\.\/[a-z0-9-]+\.md)/.test(html)) {
    failures.push(name + ': repository path leaked into generated page')
  }
  pages++
  formulas += actual
}
console.log(JSON.stringify({ pages, subtitles, formulas, images, failures }, null, 2))
if (failures.length) process.exit(1)
