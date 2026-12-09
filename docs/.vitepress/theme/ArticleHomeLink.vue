<script setup lang="ts">
import { useData, withBase } from 'vitepress'

const { frontmatter, page } = useData()
</script>

<template>
  <nav v-if="page.relativePath.startsWith('posts/') && frontmatter.pageClass === 'asb-reading'"
       class="asb-article-footer" aria-label="文章页返回入口">
    <a :href="withBase('/')">返回博客首页</a>
  </nav>
</template>

<style scoped>
.asb-article-footer {
  margin-top: 36px;
  padding-top: 16px;
  border-top: 1px solid var(--vp-c-divider);
  font-size: 14px;
}
.asb-article-footer a { color: var(--vp-c-brand-1); }
.asb-article-footer a:hover { text-decoration: underline; }
</style>
