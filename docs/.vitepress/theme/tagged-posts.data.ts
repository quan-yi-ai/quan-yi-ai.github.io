import { createContentLoader } from 'vitepress'
import { isPostTag, type PostTag } from './post-tags'
import publishedAtBySlug from './post-published-at.json'

interface TaggedPost {
  title: string
  description: string
  url: string
  tags: PostTag[]
  publishedAt: number
}

declare const data: TaggedPost[]
export { data }

const reserved = new Set(['index', 'tags', 'ai', 'systems', 'engineering', 'research'])

export default createContentLoader('posts/*.md', {
  transform(raw): TaggedPost[] {
    const collator = new Intl.Collator('zh-CN', { numeric: true })
    return raw.flatMap(({ url, frontmatter }) => {
      const slug = url.replace(/\.html$/, '').replace(/\/$/, '').split('/').pop() ?? ''
      if (!slug || slug === 'posts' || reserved.has(slug) || frontmatter.article === false) return []
      const tags: unknown = frontmatter.tags
      const title: unknown = frontmatter.title
      if (!Array.isArray(tags) || !tags.every(isPostTag) || new Set(tags).size !== tags.length) {
        throw new Error(url + ': 文章须显式填写 tags。只使用已定义标签且不能重复；不属于现有专题可填写空数组。')
      }
      if (typeof title !== 'string' || !title.trim()) {
        throw new Error(url + ': 文章缺少 title。')
      }
      const publication: unknown = (publishedAtBySlug as Record<string, string>)[slug]
      const publishedAt = typeof publication === 'string' && /T.*(?:Z|[+-]\d{2}:\d{2})$/.test(publication)
        ? Date.parse(publication) : NaN
      if (!Number.isFinite(publishedAt)) {
        throw new Error(url + ': 请在 post-published-at.json 填写带时区的首次公开时间。')
      }
      return [{ title, url, tags, publishedAt, description: typeof frontmatter.description === 'string' ? frontmatter.description : '' }]
    }).sort((a, b) => b.publishedAt - a.publishedAt || collator.compare(a.title, b.title) || a.url.localeCompare(b.url))
  },
})
