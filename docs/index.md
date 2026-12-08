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
import { computed, nextTick, ref } from 'vue'
import articleIndex from './posts/index.md?raw'

// The public article index is the only source of homepage entries.
const articleLine = /^- <strong>\[([^\]]+)\]\(\.\/([a-z0-9-]+)\.md\)<\/strong>(?:\s*—\s*(.*))?$/gm
const articles = Array.from(articleIndex.matchAll(articleLine), ([, title, slug, summary]) => ({
  title,
  url: '/posts/' + slug,
  summary
}))

const PAGE_SIZE = 10
const page = ref(1)
const pageCount = Math.max(1, Math.ceil(articles.length / PAGE_SIZE))
const start = computed(() => (page.value - 1) * PAGE_SIZE)
const visibleArticles = computed(() => articles.slice(start.value, start.value + PAGE_SIZE))
const articleHeading = ref(null)

async function changePage(target) {
  if (!Number.isInteger(target) || target < 1 || target > pageCount || target === page.value) return
  page.value = target
  await nextTick()
  articleHeading.value?.focus()
  articleHeading.value?.scrollIntoView({ block: 'start' })
}
</script>

<style scoped>
.asb-home-index { padding: clamp(1.5rem, 4vw, 3rem) 0 3rem; }
.asb-section-head { align-items: baseline; margin-bottom: .75rem; }
.asb-section-head h1 { margin: 0; font-size: clamp(1.65rem, 3vw, 2.15rem); font-weight: 700; line-height: 1.25; }
.asb-section-head .asb-description { margin: .35rem 0 0; }
.asb-home-catalog { margin: 0; padding: 0; list-style: none; }
.asb-home-catalog .asb-article { padding: 14px 2px; gap: 12px; }
.asb-home-catalog .asb-article:hover h2 { color: var(--vp-c-brand-1); }
.asb-home-catalog h2 { font-size: 1.08rem; line-height: 1.5; font-weight: 650; color: var(--vp-c-text-1); overflow-wrap: anywhere; margin: 0 0 3px; }
.asb-home-catalog p { line-height: 1.55; }
.asb-home-catalog .asb-article-arrow { width: 30px; height: 30px; }
#asb-articles-title { scroll-margin-top: calc(var(--vp-nav-height) + 1rem); }
.asb-catalog-pager { display: flex; align-items: center; flex-wrap: wrap; gap: .65rem; margin-top: 1rem; }
.asb-catalog-page-button {
  min-height: 44px;
  padding: .45rem .85rem;
  color: var(--vp-c-text-1);
  border: 1px solid var(--vp-c-divider);
  border-radius: 8px;
  background: var(--vp-c-bg-soft);
  font-size: .9rem;
}
.asb-catalog-page-button:not(:disabled):hover { border-color: var(--vp-c-brand-1); }
.asb-catalog-page-button:disabled { color: var(--vp-c-text-3); cursor: default; }
.asb-catalog-page-label { color: var(--vp-c-text-2); font-size: .9rem; line-height: 1.55; }
.asb-catalog-options { display: flex; flex-wrap: wrap; gap: .8rem; }
@media (max-width: 480px) {
  .asb-section-head { flex-wrap: wrap; gap: 8px; }
}
</style>

<div class="asb-home-index">
<div class="asb-container">
  <section id="all-articles" aria-labelledby="asb-articles-title">
    <div class="asb-section-head">
      <div><h1 id="asb-articles-title" ref="articleHeading" tabindex="-1">技术文章</h1><p class="asb-description">共 {{ articles.length }} 篇</p></div>
      <div class="asb-catalog-options"><a class="asb-more" href="/posts/">查看完整目录</a><a class="asb-more" href="/posts/tags">按标签浏览</a></div>
    </div>
    <ul id="asb-article-list" class="asb-home-catalog">
      <li v-for="article in visibleArticles" :key="article.url">
        <a class="asb-article" :href="article.url">
          <div><h2>{{ article.title }}</h2><p v-if="article.summary">{{ article.summary }}</p></div>
          <span class="asb-article-arrow" aria-hidden="true">↗</span>
        </a>
      </li>
    </ul>
    <nav v-if="pageCount > 1" class="asb-catalog-pager" aria-label="首页文章翻页">
      <button type="button" class="asb-catalog-page-button" aria-controls="asb-article-list" :disabled="page === 1" @click="changePage(page - 1)">上一页</button>
      <span class="asb-catalog-page-label" role="status" aria-atomic="true">第 {{ page }} / {{ pageCount }} 页 · 第 {{ start + 1 }}–{{ start + visibleArticles.length }} 篇</span>
      <button type="button" class="asb-catalog-page-button" aria-controls="asb-article-list" :disabled="page === pageCount" @click="changePage(page + 1)">下一页</button>
    </nav>
  </section>
</div>
</div>
