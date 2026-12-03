<script setup lang="ts">
import { computed } from 'vue'
import { useData, withBase } from 'vitepress'
import { POST_TAGS, isPostTag } from './post-tags'

const { frontmatter } = useData()
const tags = computed(() => {
  const ids: unknown = frontmatter.value.tags
  if (!Array.isArray(ids)) return []
  return ids.filter(isPostTag).map(id => POST_TAGS.find(tag => tag.id === id)!)
})
</script>

<template>
  <nav v-if="tags.length" class="asb-tags asb-article-tags" aria-label="本文标签">
    <a v-for="tag in tags" :key="tag.id" :href="withBase('/posts/tags#' + tag.id)">{{ tag.label }}</a>
  </nav>
</template>
