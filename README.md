# Quan’s Blog

**Quan’s Blog** 是一个个人技术博客，记录人工智能、计算系统、软件工程及相关领域的学习、探索和实践。

- **博客地址**：https://quan-yi-ai.github.io/
- **博客框架**：VitePress
- **部署方式**：GitHub Pages
- **内容方向**：AI 与机器学习、系统与计算、工程实践、研究与笔记

## 本地预览

需要安装 Node.js 20 或更高版本。

```bash
npm install
npm run docs:dev
```

构建静态网站：

```bash
npm run docs:build
```

## 内容管理

新增或修改文章前，先读 [写作、审阅与发布规范](AGENTS.md)，交稿前逐篇验收。

公开文章位于 `docs/posts/`，网站配置位于 `docs/.vitepress/config.mts`。

本仓库为**公开仓库**，请勿提交飞书私有文档、未审核的文章内容或任何 API 凭证。飞书文档的目录整理及发布前审核在独立的私有仓库中进行，确认公开后再迁移到这里。

### 文章标签

在 `docs/posts/` 新增文章时，在文件开头的 YAML 中补 `tags: [training, model-architecture]`。可选项是 `inference`（推理）、`hardware-communication`（硬件与通信）、`operators`（算子）、`agentic`（Agentic）、`training`（训练）、`model-architecture`（模型架构）和 `robotic`（Robotic，具身智能）。按文章实际讲解的内容打标签；不属于现有专题的文章使用 `tags: []`，仍纳入完整目录。标签页自动读取这些字段；缺少标签、重复标签或拼写错误会使构建失败。
