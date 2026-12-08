<script setup lang="ts">
import { computed } from 'vue'
import { useData, withBase } from 'vitepress'
import { POST_TAGS } from './post-tags'

const { frontmatter } = useData()
const isArticle = computed(() => Array.isArray(frontmatter.value.tags))
const currentTags = computed<string[]>(() =>
  isArticle.value ? frontmatter.value.tags : [],
)
</script>

<template>
  <nav v-if="isArticle" class="asb-reading-topics" aria-label="全站文章标签">
    <p class="asb-reading-topics-title">按标签浏览</p>
    <ul>
      <li v-for="tag in POST_TAGS" :key="tag.id">
        <a
          :href="withBase('/posts/tags#' + tag.id)"
          :class="{ 'is-related': currentTags.includes(tag.id) }"
          :aria-description="currentTags.includes(tag.id) ? '本文所属标签' : undefined"
        >{{ tag.label }}</a>
      </li>
    </ul>
    <a class="asb-reading-index-link" :href="withBase('/posts/')">全部文章</a>
  </nav>
</template>
