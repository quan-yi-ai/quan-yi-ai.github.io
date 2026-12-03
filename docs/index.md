---
layout: page
title: AI Systems & Beyond
sidebar: false
aside: false
editLink: false
lastUpdated: false
pageClass: asb-landing
---

<div class="asb-home">
<div class="asb-container">
  <section class="asb-hero">
    <div>
      <div class="asb-eyebrow">A notebook on intelligence & computing</div>
      <h1>AI Systems <em>& Beyond.</em></h1>
      <p class="asb-lead">以好奇心为起点，深入人工智能、计算系统与工程实践。记录值得反复推敲的问题，也记录通向答案的过程。</p>
      <div class="asb-actions">
        <a class="asb-button asb-button-primary" href="/posts/">探索文章 <span>↗</span></a>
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
  <section class="asb-section asb-featured">
    <div class="asb-kicker">02 / Selected writing</div>
    <div class="asb-section-head"><div><h2>精选文章</h2><p class="asb-description">从后训练、推理服务到 GPU 系统，选几篇可以直接读起的文章。</p></div><a class="asb-more" href="/posts/">全部文章 ↗</a></div>
    <a class="asb-article" href="/posts/rlinf-architecture"><div><h3>RLinf 的 Agentic RL 执行链路</h3><p>从 Runner 和 WorkerGroup 看训练、采样与权重同步如何协作。</p></div><span class="asb-article-arrow">↗</span></a>
    <a class="asb-article" href="/posts/gpu-memory-full-stack"><div><h3>GPU 显存管理：从 PyTorch 到训推共卡</h3><p>从缓存分配器出发，理解显存如何复用，以及 CUDA Graph 为什么关心虚拟地址。</p></div><span class="asb-article-arrow">↗</span></a>
    <a class="asb-article" href="/posts/rlkernel-moe-router-consistency"><div><h3>MoE 路由的训推数值一致性验证</h3><p>用独立参考实现、故障注入和首差分定位发现路由分歧。</p></div><span class="asb-article-arrow">↗</span></a>
    <a class="asb-article" href="/posts/multimodal-generation-benchmark"><div><h3>多模态文生图性能基准</h3><p>如何分别测量 AR、DiT 与 VAE，以及如何设计可复现的 A/B 对照。</p></div><span class="asb-article-arrow">↗</span></a>
    <a class="asb-article" href="/posts/transformer-parallel-attention"><div><h3>Transformer 的多维并行与跨卡通信</h3><p>从权重、激活与 KV Cache 的切分出发，理解各类并行的通信开销。</p></div><span class="asb-article-arrow">↗</span></a>
  </section>
  <div class="asb-divider"></div>
  <div class="asb-footer-note">AI Systems & Beyond　·　Keep asking better questions.</div>
</div>
</div>
