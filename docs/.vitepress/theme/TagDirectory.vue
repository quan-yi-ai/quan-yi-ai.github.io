<script setup lang="ts">
import { withBase } from 'vitepress'
import { POST_TAGS } from './post-tags'
import { data } from './tagged-posts.data'

const groups = POST_TAGS.map(tag => ({
  ...tag,
  posts: data.filter(post => post.tags.includes(tag.id)),
}))
</script>

<template>
  <div class="asb-tag-directory">
    <nav class="asb-tags" aria-label="按标签浏览">
      <a v-for="tag in groups" :key="tag.id" :href="'#' + tag.id">{{ tag.label }} <span>{{ tag.posts.length }}</span></a>
    </nav>
    <section v-for="tag in groups" :key="tag.id" :aria-labelledby="tag.id">
      <h2 :id="tag.id">{{ tag.label }}<a class="header-anchor" :href="'#' + tag.id" :aria-label="tag.label + '的链接'"></a></h2>
      <p v-if="!tag.posts.length">暂无相关文章。</p>
      <ul v-else>
        <li v-for="post in tag.posts" :key="post.url">
          <a :href="withBase(post.url)" target="_self">{{ post.title }}</a>
          <span v-if="post.description"> — {{ post.description }}</span>
        </li>
      </ul>
    </section>
  </div>
</template>
