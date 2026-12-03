export const POST_TAGS = [
  { id: 'inference', label: '推理' },
  { id: 'hardware-communication', label: '硬件与通信' },
  { id: 'operators', label: '算子' },
  { id: 'agentic', label: 'Agentic' },
  { id: 'training', label: '训练' },
  { id: 'model-architecture', label: '模型架构' },
  { id: 'robotic', label: 'Robotic' },
] as const

export type PostTag = (typeof POST_TAGS)[number]['id']

export function isPostTag(value: unknown): value is PostTag {
  return POST_TAGS.some(tag => tag.id === value)
}
