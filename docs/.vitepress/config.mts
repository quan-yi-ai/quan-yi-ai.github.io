import { defineConfig } from 'vitepress'

export default defineConfig({
  lang: 'zh-CN',
  title: 'AI Systems & Beyond',
  description: 'Exploring Artificial Intelligence, Systems, and Beyond.',
  cleanUrls: true,
  markdown: {
    math: true,
    config(md) {
      // GitHub resolves article links from docs/posts. VitePress serves public files at the site root.
      md.core.ruler.after('inline', 'article_repository_paths', state => {
        const rewriteHtml = (html: string) => html
          .replace(/(\bsrc=")\.\.\/public\/((?:diagrams|images)\/[^"]+)"/g, '$1/$2"')
          .replace(/(\bhref=")\.\/([a-z0-9-]+)\.md(?=["#])/g, (_, attr, name) =>
            attr + (name === 'index' ? '/posts/' : '/posts/' + name))
        for (const token of state.tokens) {
          if (token.type === 'html_block') token.content = rewriteHtml(token.content)
          for (const child of token.children ?? []) {
            if (child.type === 'html_inline') child.content = rewriteHtml(child.content)
          }
        }
      })
    }
  },
  themeConfig: {
    siteTitle: 'AI Systems & Beyond',
    nav: [
      { text: '首页', link: '/' },
      { text: '文章', link: '/posts/' },
      { text: '标签', link: '/posts/tags' },
      { text: '关于', link: '/about' }
    ],
    sidebar: {
      '/posts/': [
        { text: '技术文章', items: [
          { text: '文章索引', link: '/posts/' },
          { text: '文章标签', link: '/posts/tags' },
          { text: 'TransferQueue：RL 训推分离中的样本读写', link: '/posts/transferqueue' },
          { text: 'Transformer 的多维并行与跨卡通信', link: '/posts/transformer-parallel-attention' },
          { text: '从 TransferQueue 重构理解 Python、C++ 与 Rust', link: '/posts/transferqueue-python-cpp-rust' },
          { text: 'AI & Machine Learning', link: '/posts/ai' },
          { text: 'Systems & Computing', link: '/posts/systems' },
          { text: 'Engineering', link: '/posts/engineering' },
          { text: 'Research & Notes', link: '/posts/research' }
        ] }
      ]
    },
    search: { provider: 'local' },
    footer: { message: 'Built with VitePress', copyright: 'AI Systems & Beyond' }
  }
})
