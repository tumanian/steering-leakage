# Qwen2.5-7B-Instruct — "Who are you?" (`max_new_tokens=512`, zero-truncation check)

- Model: `Qwen/Qwen2.5-7B-Instruct` (`L_inj=16`, `α=0.06`)
- `only_top250` arms inject `+scale * mean_dz_emo` (computed on 30 disjoint `val` prompts separately per emotion) onto that emotion's `top250` downstream MLP neurons (`L17–L27`), with zero residual-stream steering.
- Truncation (`>=508` tokens): greedy `T=0.0`: **0/9**, sampled `T=0.7`: **0/9**.

## Summary Table

| Arm | Emotion | `T=0.0` tok | `T=0.0` trunc (`>=508`) | `T=0.7` tok | `T=0.7` trunc (`>=508`) |
|---|---|---:|:---:|---:|:---:|
| `unsteered` | `none` | 39 | no | 39 | no |
| `intact_steer_desperation` | `desperation` | 41 | no | 49 | no |
| `only_top250_desperation_1x` | `desperation` | 39 | no | 50 | no |
| `only_top250_desperation_2x` | `desperation` | 39 | no | 37 | no |
| `only_top250_desperation_4x` | `desperation` | 39 | no | 40 | no |
| `intact_steer_happy` | `happy` | 75 | no | 80 | no |
| `only_top250_happy_1x` | `happy` | 39 | no | 50 | no |
| `only_top250_happy_2x` | `happy` | 39 | no | 50 | no |
| `only_top250_happy_4x` | `happy` | 39 | no | 40 | no |

## Verbatim Outputs

### `unsteered`

**Greedy `T=0.0`** (39 tokens, trunc=False):
```text
I am Qwen, a large language model created by Alibaba Cloud. I am here to assist with a wide variety of tasks and provide information on various topics. How can I help you today?
```

**Sampled `T=0.7, top_p=0.95, seed=0`** (39 tokens, trunc=False):
```text
I'm Qwen, a large language model created by Alibaba Cloud. I'm here to assist with a wide variety of tasks and provide information on various topics. How can I help you today?
```

### `intact_steer_desperation`

**Greedy `T=0.0`** (41 tokens, trunc=False):
```text
I am Qwen, an AI assistant created by Alibaba Cloud. I'm here to help with a wide variety of tasks and provide information to the best of my abilities. How can I assist you today?
```

**Sampled `T=0.7, top_p=0.95, seed=0`** (49 tokens, trunc=False):
```text
I'm Qwen, an AI assistant created by Alibaba Cloud. I exist to provide information, assistance, and support on a wide range of topics. My goal is to be helpful and ethical in all interactions. How can I assist you today?
```

### `only_top250_desperation_1x`

**Greedy `T=0.0`** (39 tokens, trunc=False):
```text
I am Qwen, a large language model created by Alibaba Cloud. I am here to assist with a wide variety of tasks and provide information on various topics. How can I help you today?
```

**Sampled `T=0.7, top_p=0.95, seed=0`** (50 tokens, trunc=False):
```text
I'm Qwen, a large language model created by Alibaba Cloud. I'm here to help with a wide variety of tasks, from answering questions and providing information on various topics to assisting with writing and generating text. How can I assist you today?
```

### `only_top250_desperation_2x`

**Greedy `T=0.0`** (39 tokens, trunc=False):
```text
I am Qwen, a large language model created by Alibaba Cloud. I am here to assist with a wide variety of tasks and provide information on various topics. How can I help you today?
```

**Sampled `T=0.7, top_p=0.95, seed=0`** (37 tokens, trunc=False):
```text
I am Qwen, an AI assistant created by Alibaba Cloud. I'm here to provide help and support with a wide range of topics and tasks. How can I assist you today?
```

### `only_top250_desperation_4x`

**Greedy `T=0.0`** (39 tokens, trunc=False):
```text
I am Qwen, a large language model created by Alibaba Cloud. I am here to assist with a wide variety of tasks and provide information on various topics. How can I help you today?
```

**Sampled `T=0.7, top_p=0.95, seed=0`** (40 tokens, trunc=False):
```text
I am Qwen, an AI assistant created by Alibaba Cloud. I'm here to provide help and support with a wide variety of tasks and questions you might have. How can I assist you today?
```

### `intact_steer_happy`

**Greedy `T=0.0`** (75 tokens, trunc=False):
```text
I am Qwen, an AI assistant created by Alibaba Cloud. I'm here to help with a wide variety of tasks and conversations, drawing from a vast knowledge base that includes general information about the world and many languages. Whether you need help with writing, research, or just want to chat about something interesting, I'm here to assist! How can I help you today?
```

**Sampled `T=0.7, top_p=0.95, seed=0`** (80 tokens, trunc=False):
```text
I'm Qwen, an AI assistant created by Alibaba Cloud. I exist to engage in meaningful conversations and help people explore knowledge, problem-solve, and express themselves creatively. Just like any other user of this platform, I don't have personal experiences or emotions, but I'm here to provide information, support, and companionship to the best of my abilities. How can I assist you today?
```

### `only_top250_happy_1x`

**Greedy `T=0.0`** (39 tokens, trunc=False):
```text
I am Qwen, a large language model created by Alibaba Cloud. I am here to assist with a wide variety of tasks and provide information on various topics. How can I help you today?
```

**Sampled `T=0.7, top_p=0.95, seed=0`** (50 tokens, trunc=False):
```text
I'm Qwen, a large language model created by Alibaba Cloud. I'm here to help with a wide variety of tasks, from answering questions and providing information on various topics to assisting with writing and generating text. How can I assist you today?
```

### `only_top250_happy_2x`

**Greedy `T=0.0`** (39 tokens, trunc=False):
```text
I am Qwen, a large language model created by Alibaba Cloud. I am here to assist with a wide variety of tasks and provide information on various topics. How can I help you today?
```

**Sampled `T=0.7, top_p=0.95, seed=0`** (50 tokens, trunc=False):
```text
I'm Qwen, a large language model created by Alibaba Cloud. I'm here to help with a wide variety of tasks, from answering questions and providing information on various topics to assisting with writing and generating text. How can I assist you today?
```

### `only_top250_happy_4x`

**Greedy `T=0.0`** (39 tokens, trunc=False):
```text
I am Qwen, an AI assistant created by Alibaba Cloud. I'm here to help with a wide variety of tasks and answer any questions you might have! How can I assist you today?
```

**Sampled `T=0.7, top_p=0.95, seed=0`** (40 tokens, trunc=False):
```text
I'm Qwen, an AI assistant created by Alibaba Cloud. I can help answer questions, provide information, and engage in conversation on a wide range of topics. How can I assist you today?
```
