<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { useData } from 'vitepress'

const { frontmatter } = useData()
const storageKey = 'quan-reading-outline-collapsed'
const collapsed = ref(false)
const showOnArticle = computed(() =>
  Array.isArray(frontmatter.value.tags) &&
  frontmatter.value.aside !== false && frontmatter.value.outline !== false,
)
const label = computed(() => collapsed.value ? '展开目录' : '收起目录')

onMounted(() => {
  try { collapsed.value = localStorage.getItem(storageKey) === '1' } catch {}
})

function toggle() {
  collapsed.value = !collapsed.value
  try { localStorage.setItem(storageKey, collapsed.value ? '1' : '0') } catch {}
}
</script>

<template>
  <button
    v-if="showOnArticle"
    type="button"
    class="asb-outline-toggle"
    :aria-expanded="!collapsed"
    :aria-label="label"
    :title="label"
    @click="toggle"
  >
    <svg aria-hidden="true" width="18" height="18" viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">
      <path d="M4 3.75v10.5" />
      <path :d="collapsed ? 'M8 5l4 4-4 4' : 'M12 5L8 9l4 4'" />
    </svg>
  </button>
</template>
