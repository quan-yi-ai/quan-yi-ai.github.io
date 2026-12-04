---
layout: page
title: AI Systems & Beyond
sidebar: false
aside: false
editLink: false
lastUpdated: false
pageClass: asb-landing
---

<script setup>
import articleIndex from './posts/index.md?raw'

// The public article index is the only source of homepage entries.
const articleLine = /^- <strong>\[([^\]]+)\]\(\.\/([a-z0-9-]+)\.md\)<\/strong>(?:\s*—\s*(.*))?$/gm
const articles = Array.from(articleIndex.matchAll(articleLine), ([, title, slug, summary]) => ({
  title,
  url: '/posts/' + slug,
  summary
}))
</script>

<style scoped>
#all-articles { scroll-margin-top: calc(var(--vp-nav-height) + 1rem); }
.asb-home-catalog { margin: 0; padding: 0; list-style: none; }
.asb-home-catalog .asb-article { padding: 14px 2px; gap: 12px; }
.asb-home-catalog .asb-article:hover h3 { color: var(--vp-c-brand-1); }
.asb-home-catalog h3 { font-size: 1.08rem; line-height: 1.5; overflow-wrap: anywhere; margin: 0 0 3px; }
.asb-home-catalog p { line-height: 1.55; }
.asb-home-catalog .asb-article-arrow { width: 30px; height: 30px; }
@media (max-width: 480px) {
  .asb-featured .asb-section-head { flex-wrap: wrap; gap: 8px; }
}
</style>

<div class="asb-home">
<div class="asb-container">
  <section class="asb-hero">
    <div>
      <div class="asb-eyebrow">A notebook on intelligence & computing</div>
      <h1>AI Systems <em>& Beyond.</em></h1>
      <p class="asb-lead">以好奇心为起点，深入人工智能、计算系统与工程实践。记录值得反复推敲的问题，也记录通向答案的过程。</p>
      <div class="asb-actions">
        <a class="asb-button asb-button-primary" href="#all-articles">探索文章 <span>↗</span></a>
        <a class="asb-button asb-button-secondary" href="/about">关于这里 <span>→</span></a>
      </div>
    </div>
    <div class="asb-orbit" aria-hidden="true">
      <svg viewBox="0 0 520 440" xmlns="http://www.w3.org/2000/svg">
        <defs>
          <radialGradient id="core-glow"><stop stop-color="#83f3a8" stop-opacity=".35"/><stop offset="1" stop-color="#83f3a8" stop-opacity="0"/></radialGradient>
          <linearGradient id="signal-stroke" x1="0" x2="1" y1="0" y2="1"><stop stop-color="#83f3a8"/><stop offset="1" stop-color="#349b6c"/></linearGradient>
        </defs>
        <circle cx="260" cy="220" r="190" fill="url(#core-glow)"/>
        <circle cx="260" cy="220" r="139" fill="none" stroke="#619b76" stroke-opacity=".27"/>
        <circle cx="260" cy="220" r="99" fill="none" stroke="#619b76" stroke-opacity=".35" stroke-dasharray="3 8"/>
        <circle cx="260" cy="220" r="57" fill="none" stroke="#83f3a8" stroke-opacity=".55"/>
        <ellipse cx="260" cy="220" rx="214" ry="87" transform="rotate(-36 260 220)" fill="none" stroke="url(#signal-stroke)" stroke-opacity=".55"/>
        <ellipse cx="260" cy="220" rx="206" ry="80" transform="rotate(44 260 220)" fill="none" stroke="#55ab82" stroke-opacity=".4"/>
        <path d="M77 220H443 M260 37V403" stroke="#80d9a0" stroke-opacity=".12" stroke-dasharray="3 10"/>
        <g stroke="#83f3a8" stroke-opacity=".75" fill="#14251a">
          <circle cx="260" cy="220" r="10" fill="#9ffab9" stroke="none"/>
          <circle cx="116" cy="128" r="7"/><circle cx="421" cy="143" r="6"/><circle cx="379" cy="318" r="7"/><circle cx="149" cy="331" r="6"/>
        </g>
        <g fill="#b2ebc3" font-family="monospace" font-size="11" letter-spacing="1.2">
          <text x="58" y="116">LEARN</text><text x="392" y="126">BUILD</text><text x="388" y="344">EXPLORE</text><text x="85" y="350">THINK</text>
        </g>
        <path d="M260 195l15 25-15 25-15-25z" fill="none" stroke="#e3ffe9" stroke-width="1.5"/>
      </svg>
      <span class="asb-orbit-label">IDEAS → SYSTEMS → INSIGHTS</span>
    </div>
  </section>
  <div class="asb-divider"></div>
  <section class="asb-section">
    <div class="asb-kicker">01 / Fields of exploration</div>
    <div class="asb-section-head"><div><h2>探索领域</h2><p class="asb-description">从算法理解，到系统实现；从原理分析，到真实工程。</p></div></div>
    <div class="asb-topics">
      <a class="asb-topic" href="/posts/ai"><span class="asb-topic-index">01 / AI</span><span class="asb-topic-icon">✳</span><strong>Artificial Intelligence</strong><small>机器学习 · 强化学习 · 多模态 · 具身智能</small></a>
      <a class="asb-topic" href="/posts/systems"><span class="asb-topic-index">02 / SYSTEMS</span><span class="asb-topic-icon">⌘</span><strong>Systems & Computing</strong><small>系统架构 · 并行计算 · GPU · 分布式</small></a>
      <a class="asb-topic" href="/posts/engineering"><span class="asb-topic-index">03 / BUILD</span><span class="asb-topic-icon">⌁</span><strong>Engineering</strong><small>源码阅读 · 系统实现 · 性能优化 · 开源</small></a>
      <a class="asb-topic" href="/posts/research"><span class="asb-topic-index">04 / NOTES</span><span class="asb-topic-icon">◇</span><strong>Research & Notes</strong><small>论文研读 · 技术笔记 · 实验与思考</small></a>
    </div>
  </section>
  <div class="asb-divider"></div>
  <section id="all-articles" class="asb-section asb-featured" aria-labelledby="asb-articles-title">
    <div class="asb-kicker">02 / Writing</div>
    <div class="asb-section-head">
      <div><h2 id="asb-articles-title">全部文章</h2><p class="asb-description">共 {{ articles.length }} 篇。可以逐篇浏览，也可以从上方专栏按主题选读。</p></div>
      <a class="asb-more" href="/posts/tags">按标签浏览</a>
    </div>
    <ul class="asb-home-catalog">
      <li v-for="article in articles" :key="article.url">
        <a class="asb-article" :href="article.url">
          <div><h3>{{ article.title }}</h3><p v-if="article.summary">{{ article.summary }}</p></div>
          <span class="asb-article-arrow" aria-hidden="true">↗</span>
        </a>
      </li>
    </ul>
  </section>
  <div class="asb-divider"></div>
  <div class="asb-footer-note">AI Systems & Beyond　·　Keep asking better questions.</div>
</div>
</div>
