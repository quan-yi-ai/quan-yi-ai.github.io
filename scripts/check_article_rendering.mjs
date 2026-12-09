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
  // The breadcrumb must go to the real directory document even when a
  // reader's open VitePress tab has an older client bundle.
  if (source.includes('class="asb-story-breadcrumb"') &&
      !/<div class="asb-story-breadcrumb"><a href="\/posts\/" target="_self"/.test(html)) {
    failures.push(name + ': return-to-list must use a same-tab document navigation')
  }
  if (/^pageClass: asb-reading$/m.test(source)) {
    if (/class="pager-link (?:prev|next)"/.test(html)) failures.push(name + ': article footer contains a pager')
    if (!/<nav[^>]+class="asb-article-footer"[^>]*>\s*<a[^>]+href="\/"[^>]*>返回博客首页<\/a>/.test(html)) {
      failures.push(name + ': article footer must link back to the blog home')
    }
  }
  const unsupportedFence = source.match(/^ {0,3}`{3,}[ \t]*(mermaid|math|latex|tex)[ \t]*$/mi)
  if (unsupportedFence) failures.push(name + ': unrendered diagram or formula code fence (' + unsupportedFence[1] + ')')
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
  const responsiveSources = [...source.matchAll(/<source\b[^>]*\bsrcset="\.\.\/public(\/diagrams\/mobile\/[^"]+)"/g)]
    .map(([, src]) => src)
  for (const src of responsiveSources) {
    if (!html.includes(`srcset="${src}"`) || !fs.existsSync(path.join(dist, src))) {
      failures.push(name + ': responsive figure is missing from build: ' + src)
    }
  }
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
  const articleFigures = [...html.matchAll(/<figure\b[^>]*>([\s\S]*?)<\/figure>/gi)]
    .map(([, figure]) => figure).filter(figure => /<img\b/.test(figure))
  const localArticleImages = renderedImages.filter(src => /^\/(?:diagrams|images)\//.test(src)).length
  const wrappedArticleImages = articleFigures.reduce((count, figure) =>
    count + [...figure.matchAll(/<img\b/g)].length, 0)
  if (wrappedArticleImages !== localArticleImages) failures.push(name + ': an article image is outside its figure')
  for (const figure of articleFigures) {
    const caption = /<figcaption\b[^>]*>([\s\S]*?)<\/figcaption>/i.exec(figure)
    if (!caption || !caption[1].replace(/<[^>]*>/g, '').trim() ||
        caption.index < figure.lastIndexOf('<img')) {
      failures.push(name + ': a figure has no separate caption below its image')
    }
  }
  for (const [, , inner] of html.matchAll(/<(td|th)\b[^>]*>([\s\S]*?)<\/\1>/gi)) {
    const cellText = inner.replace(/<(code|pre|mjx-container)\b[^>]*>[\s\S]*?<\/\1>/gi, '')
      .replace(/<[^>]*>/g, '')
    if (/\$\$|\$[^$\n]+\$|\\(?:frac|operatorname|begin|mathrm)\b|\*\*/.test(cellText)) {
      failures.push(name + ': raw formula or Markdown in a table cell')
    }
  }
  pages++
  formulas += actual
}
console.log(JSON.stringify({ pages, subtitles, formulas, images, failures }, null, 2))
if (failures.length) process.exit(1)
