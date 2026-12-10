import { defineConfig } from 'vitepress'

export default defineConfig({
  lang: 'zh-CN',
  title: 'Quan’s Blog',
  description: '大模型训练与推理、GPU 算子和分布式系统。',
  cleanUrls: true,
  transformPageData(page) {
    if (page.relativePath.startsWith('posts/') && page.frontmatter.pageClass === 'asb-reading') {
      page.frontmatter.prev = false
      page.frontmatter.next = false
    }
  },
  markdown: {
    math: true,
    config(md) {
      // The SVG itself must not scroll. Only the outer block handles wide equations.
      const renderMathBlock = md.renderer.rules.math_block
      if (renderMathBlock) {
        md.renderer.rules.math_block = (tokens, idx, options, env, self) => {
          const math = renderMathBlock(tokens, idx, options, env, self)
          if (!math.startsWith('<mjx-container ')) return math
          return '<div class="asb-display-math" role="group" aria-label="数学公式" tabindex="0">' +
            math.replace(/^<mjx-container tabindex="0" /, '<mjx-container ') + '</div>\n'
        }
      }
      // GitHub resolves article links from docs/posts. VitePress serves public files at the site root.
      md.core.ruler.after('inline', 'article_repository_paths', state => {
        const isShortHeader = (label: string) => {
          const plain = label.trim()
          return Array.from(plain).length > 0 && Array.from(plain).length <= 8
        }
        const rewriteHtml = (html: string) => html
          .replace(/(\b(?:src|srcset)=")\.\.\/public\/((?:diagrams|images)\/[^"]+)"/g, '$1/$2"')
          .replace(/(\bhref=")\.\/([a-z0-9-]+)\.md(?=["#])/g, (_, attr, name) =>
            attr + (name === 'index' ? '/posts/' : '/posts/' + name))
          .replace(/(<div class="asb-story-breadcrumb"><a href="\/posts\/")/g, '$1 target="_self"')
          .replace(/<th(\s[^>]*)?>([^<>]+)<\/th>/g, (whole, attrs = '', label) =>
            isShortHeader(label) && !/\bclass=/.test(attrs)
              ? '<th' + attrs + ' class="asb-short-th">' + label + '</th>'
              : whole)
        const isMetricsLink = (href: string | null) =>
          href === './llm-performance-metrics.md' || href === '/posts/llm-performance-metrics'
        for (const [i, token] of state.tokens.entries()) {
          if (token.type === 'th_open') {
            const label = state.tokens[i + 1]?.children
              ?.filter(child => child.type === 'text' || child.type === 'code_inline')
              .map(child => child.content).join('') ?? ''
            if (isShortHeader(label)) token.attrJoin('class', 'asb-short-th')
          }
          if (token.type === 'html_block') token.content = rewriteHtml(token.content)
          for (const child of token.children ?? []) {
            if (child.type === 'html_inline') child.content = rewriteHtml(child.content)
            if (child.type === 'link_open' && isMetricsLink(child.attrGet('href'))) {
              child.attrSet('href', '/posts/llm-performance-metrics')
              child.attrSet('target', '_self')
            }
          }
        }
      })
    }
  },
  themeConfig: {
    siteTitle: 'Quan’s Blog',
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
          { text: 'TransferQueue 重构：为什么用 Rust 而不是 C++？', link: '/posts/transferqueue-python-cpp-rust' },
          { text: '语言基础', link: '/posts/#语言基础' }
        ] }
      ]
    },
    outline: { label: '本页目录' },
    sidebarMenuLabel: '文章导航',
    returnToTopLabel: '返回顶部',
    darkModeSwitchLabel: '显示模式',
    docFooter: { prev: '上一篇', next: '下一篇' },
    search: {
      provider: 'local',
      options: {
        translations: {
          button: { buttonText: '搜索', buttonAriaLabel: '搜索文章' },
          modal: {
            displayDetails: '显示详细结果',
            resetButtonTitle: '清空搜索',
            backButtonTitle: '关闭搜索',
            noResultsText: '未找到匹配结果：',
            footer: { selectText: '选择', navigateText: '切换', closeText: '关闭' }
          }
        }
      }
    },
    footer: { copyright: 'Quan’s Blog' }
  }
})
