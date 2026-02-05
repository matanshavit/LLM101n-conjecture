# Chapter 16: Deployment (API, Web App)

> Building a functioning web app similar to ChatGPT -- the Storyteller AI

This chapter bridges everything from the course -- from training and finetuning a language model to putting it in the hands of real users. Deployment covers the full stack: serving the model efficiently, exposing it through APIs, building a frontend, and running it reliably in production.

---

## Table of Contents

1. [Core Concepts: LLM Inference Serving](#1-core-concepts-llm-inference-serving)
2. [Serving Frameworks](#2-serving-frameworks)
3. [API Development](#3-api-development)
4. [Frontend Options](#4-frontend-options)
5. [Application Frameworks](#5-application-frameworks)
6. [Production Concerns](#6-production-concerns)
7. [Storyteller App Architecture](#7-storyteller-app-architecture)
8. [Cost of Serving and Latency Optimization](#8-cost-of-serving-and-latency-optimization)
9. [Open-Source vs Hosted APIs](#9-open-source-vs-hosted-apis)
10. [Key Resources](#10-key-resources)

---

## 1. Core Concepts: LLM Inference Serving

### The Inference Server Pipeline

An LLM inference server sits between the raw model weights (on GPU) and client applications. The fundamental pipeline is:

```
Client Request (prompt)
    -> Tokenization
    -> Prefill (process all input tokens in parallel)
    -> Decode (generate output tokens autoregressively, one at a time)
    -> Detokenization
    -> Response (generated text)
```

The two computationally distinct phases -- **prefill** and **decode** -- have different bottlenecks:
- **Prefill** is compute-bound (processing all input tokens at once through attention)
- **Decode** is memory-bandwidth-bound (reading KV cache and model weights for each new token)

This connects directly to Chapter 12 (KV-cache) and Chapter 13 (Quantization) -- those optimizations are what make serving practical.

### REST API Design for LLM Serving

The industry has converged on the **OpenAI Chat Completions API** format as a de facto standard. Nearly every serving framework now implements this interface:

**Endpoint:** `POST /v1/chat/completions`

**Request:**
```json
{
  "model": "storyteller-v1",
  "messages": [
    {"role": "system", "content": "You are a creative storyteller..."},
    {"role": "user", "content": "Tell me a story about a dragon"}
  ],
  "temperature": 0.8,
  "max_tokens": 1024,
  "stream": true
}
```

**Non-streaming response:**
```json
{
  "id": "chatcmpl-abc123",
  "object": "chat.completion",
  "created": 1706000000,
  "model": "storyteller-v1",
  "choices": [{
    "index": 0,
    "message": {"role": "assistant", "content": "Once upon a time..."},
    "finish_reason": "stop"
  }],
  "usage": {"prompt_tokens": 25, "completion_tokens": 150, "total_tokens": 175}
}
```

**Why this matters:** By implementing an OpenAI-compatible API, your Storyteller app can be used with any client library or tool that speaks the OpenAI protocol -- the official OpenAI Python SDK, LangChain, Open WebUI, and hundreds of other tools.

- OpenAI API Reference: https://platform.openai.com/docs/api-reference/chat

### Streaming: SSE vs WebSockets

For chat applications, **streaming** is essential -- users expect to see tokens appear as they are generated, not wait for the entire response.

#### Server-Sent Events (SSE)

SSE is the dominant approach for LLM streaming and is what OpenAI, Anthropic, and virtually all LLM APIs use:

- **Unidirectional:** Server pushes data to client over a standard HTTP connection
- **Simple:** Works over regular HTTP/1.1 or HTTP/2, no special infrastructure needed
- **Auto-reconnect:** Built into the browser EventSource API
- **Format:** `text/event-stream` MIME type, each chunk prefixed with `data: `

```
data: {"choices": [{"delta": {"content": "Once"}}]}

data: {"choices": [{"delta": {"content": " upon"}}]}

data: {"choices": [{"delta": {"content": " a"}}]}

data: [DONE]
```

SSE is preferred for LLM serving because:
- Chat completions are inherently unidirectional (server streams tokens to client)
- Standard HTTP means no special load balancer configuration
- Compatible with CDNs, proxies, and existing web infrastructure
- Natively supported by FastAPI's `StreamingResponse`

#### WebSockets

WebSockets provide full-duplex, bidirectional communication:

- **Bidirectional:** Both client and server can send messages at any time
- **Persistent connection:** Stays open for ongoing communication
- **Lower overhead per message:** No HTTP headers on each frame
- **More complex:** Requires WebSocket-aware load balancers and proxies

WebSockets are better suited for scenarios like:
- Real-time collaborative editing of stories
- Interactive applications where the client sends frequent updates during generation (e.g., "stop generating" signals)
- Multiplayer or multi-agent chat scenarios

**Recommendation for the Storyteller app:** Start with SSE (simpler, sufficient for chat). Add WebSockets only if you need bidirectional real-time features.

### Batching Strategies

Batching is the single most important optimization for serving throughput. Without batching, a GPU serving one request at a time wastes most of its compute capacity.

#### Static (Naive) Batching

- Collect a fixed number of requests, process them together
- All requests in the batch must wait until the **longest** one finishes
- Simple to implement but wastes GPU resources on padding
- GPU utilization: typically 30-60%
- Best for offline/batch processing (e.g., nightly story generation)

```
Request A: 50 tokens   [====].................. (idle, waiting)
Request B: 200 tokens  [====================]
Request C: 30 tokens   [==].................... (idle, waiting)
                       ^--- all must wait for B to finish
```

#### Continuous (In-Flight) Batching

- Process requests at the **iteration level** (per-token), not the request level
- When one request finishes, immediately insert a new request into the batch
- No wasted GPU cycles waiting for the longest request
- GPU utilization: typically 80-95%
- Achieves up to **23x throughput improvement** over naive batching (per Anyscale benchmarks)
- Used by vLLM, TGI, TensorRT-LLM, and all modern serving frameworks

```
Request A: [====] -> slot freed, Request D starts immediately
Request B: [====================]
Request C: [==] -> slot freed, Request E starts immediately
Request D:       [========]
Request E:         [============]
```

The key innovation enabling continuous batching is **PagedAttention** (from vLLM), which manages KV cache memory like an operating system's virtual memory -- allocating and freeing memory blocks dynamically rather than pre-allocating for maximum sequence length.

- Anyscale blog on continuous batching: https://www.anyscale.com/blog/continuous-batching-llm-inference
- BentoML LLM Inference Handbook on batching: https://bentoml.com/llm/inference-optimization/static-dynamic-continuous-batching

---

## 2. Serving Frameworks

### vLLM

**The most popular open-source LLM serving engine.**

vLLM is a high-throughput, memory-efficient inference and serving engine built around **PagedAttention**. It has become the default choice for self-hosted LLM serving.

**Key features:**
- PagedAttention for near-zero KV cache memory waste
- Continuous batching with iteration-level scheduling
- OpenAI-compatible API server out of the box
- Tensor parallelism, pipeline parallelism, and expert parallelism for distributed inference
- Supports NVIDIA GPUs (CUDA), AMD GPUs (ROCm), Intel GPUs, Apple Silicon, TPUs
- Quantization support: GPTQ, AWQ, FP8, INT8, and more
- Speculative decoding for lower latency
- Prefix caching for common system prompts
- LoRA adapter hot-swapping (relevant: serving multiple fine-tuned Storyteller variants)

**Quick start:**
```bash
pip install vllm
vllm serve meta-llama/Llama-3.1-8B-Instruct
# Server now running at http://localhost:8000 with OpenAI-compatible API
```

**Usage with OpenAI client:**
```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")
response = client.chat.completions.create(
    model="meta-llama/Llama-3.1-8B-Instruct",
    messages=[{"role": "user", "content": "Tell me a story"}],
    stream=True
)
for chunk in response:
    print(chunk.choices[0].delta.content, end="")
```

- GitHub: https://github.com/vllm-project/vllm
- Documentation: https://docs.vllm.ai/en/latest/
- CLI reference: https://docs.vllm.ai/en/stable/cli/serve/

### HuggingFace Text Generation Inference (TGI)

**Production-grade serving from the HuggingFace ecosystem.**

TGI is a toolkit for deploying and serving LLMs, developed by HuggingFace. As of late 2025, TGI entered **maintenance mode**, meaning it receives only bug fixes and minor updates -- new development has shifted to multi-backend approaches integrating vLLM and TensorRT-LLM.

**Key features:**
- Continuous batching and streaming via SSE
- Flash Attention, Paged Attention, and custom CUDA kernels
- Quantization support (bitsandbytes, GPTQ, AWQ, EETQ, Marlin)
- OpenAI-compatible API
- Prometheus metrics and OpenTelemetry tracing (production-ready observability)
- Token streaming and logit warping controls
- Multi-backend support (TensorRT-LLM, vLLM backends)
- Docker-first deployment with official images

**Quick start:**
```bash
docker run --gpus all -p 8080:80 \
  ghcr.io/huggingface/text-generation-inference:latest \
  --model-id meta-llama/Llama-3.1-8B-Instruct
```

**Note:** Despite maintenance mode, TGI remains widely used on HuggingFace Inference Endpoints and is still a solid choice if you are already in the HuggingFace ecosystem.

- GitHub: https://github.com/huggingface/text-generation-inference
- Documentation: https://huggingface.co/docs/text-generation-inference/en/index
- Multi-backend blog post: https://huggingface.co/blog/tgi-multi-backend

### NVIDIA Triton Inference Server + TensorRT-LLM

**Maximum performance on NVIDIA hardware, enterprise-grade.**

TensorRT-LLM compiles LLMs into highly optimized TensorRT engines for NVIDIA GPUs. Triton Inference Server provides the serving infrastructure (scheduling, batching, multi-model management).

**Key features:**
- State-of-the-art performance on NVIDIA GPUs (often fastest in benchmarks)
- In-flight batching (continuous batching)
- FP8, INT8, INT4 quantization with minimal accuracy loss
- Multi-GPU and multi-node support
- KV cache optimization and paged attention
- Tool calling support with Llama 3 and Mistral models
- OpenAI-compatible frontend
- Prometheus metrics, health checks, model management API

**When to use:** When you need maximum throughput on NVIDIA hardware and are willing to invest in the more complex setup. Best for large-scale production deployments.

**Trade-off:** More complex setup than vLLM or TGI. Requires compiling models into TensorRT engines. Less flexible for rapid prototyping.

- TensorRT-LLM GitHub: https://github.com/NVIDIA/TensorRT-LLM
- TensorRT-LLM Docs: https://docs.nvidia.com/tensorrt-llm/index.html
- Triton Inference Server: https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/getting_started/trtllm_user_guide.html
- Quick start guide: https://nvidia.github.io/TensorRT-LLM/quick-start-guide.html

### Ollama

**The simplest path to running LLMs locally.**

Ollama packages model weights, configuration, and runtime into a single "Modelfile" format (inspired by Dockerfiles). It is designed for local development and personal use.

**Key features:**
- One-command model download and serving: `ollama run llama3.1`
- REST API at `http://localhost:11434`
- OpenAI-compatible Chat Completions API
- Structured output support (JSON schema constraints)
- Python and JavaScript SDKs
- GPU acceleration: NVIDIA CUDA, Apple Metal, AMD ROCm
- Modelfile format for custom model packaging
- Streaming support via SSE

**Quick start:**
```bash
# Install
curl -fsSL https://ollama.com/install.sh | sh

# Run a model (downloads automatically)
ollama run llama3.1:8b

# Use the API
curl http://localhost:11434/v1/chat/completions \
  -d '{"model": "llama3.1:8b", "messages": [{"role": "user", "content": "Tell me a story"}]}'
```

**When to use:** Local development, prototyping, personal use. Not designed for high-throughput production serving, but excellent for development and testing your Storyteller app before deploying with vLLM or TGI.

- Website: https://ollama.com
- GitHub: https://github.com/ollama/ollama
- API docs: https://github.com/ollama/ollama/blob/main/docs/api.md

### Framework Comparison Summary

| Feature | vLLM | TGI | TensorRT-LLM + Triton | Ollama |
|---|---|---|---|---|
| **Primary use** | Production serving | Production serving | Max perf on NVIDIA | Local dev |
| **Throughput** | Very high | High | Highest (NVIDIA) | Moderate |
| **Setup complexity** | Low | Low (Docker) | High | Very low |
| **OpenAI-compatible** | Yes | Yes | Yes | Yes |
| **Continuous batching** | Yes | Yes | Yes | No |
| **Hardware support** | Multi-vendor | NVIDIA, AMD | NVIDIA only | Multi-vendor |
| **Status (2025)** | Active development | Maintenance mode | Active development | Active development |

---

## 3. API Development

### FastAPI for LLM Serving

FastAPI is the standard Python framework for building LLM API servers. It is fast, async-native, and generates OpenAPI documentation automatically.

- FastAPI documentation: https://fastapi.tiangolo.com
- FastAPI GitHub: https://github.com/fastapi/fastapi

**Why FastAPI for LLM APIs:**
- **Async/await native:** Essential for handling concurrent requests while the GPU processes batches
- **StreamingResponse:** Built-in support for SSE streaming
- **Pydantic models:** Request/response validation matching the OpenAI schema
- **Auto-generated docs:** Swagger UI at `/docs` for testing endpoints
- **High performance:** Built on Starlette (ASGI), comparable to Node.js/Go for I/O-bound work

#### Minimal LLM API Server

```python
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import json
import asyncio

app = FastAPI(title="Storyteller API")

class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    model: str = "storyteller-v1"
    messages: list[Message]
    temperature: float = 0.8
    max_tokens: int = 1024
    stream: bool = False

class ChatResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    choices: list[dict]
    usage: dict

@app.post("/v1/chat/completions")
async def chat_completions(request: ChatRequest):
    if request.stream:
        return StreamingResponse(
            generate_stream(request),
            media_type="text/event-stream"
        )
    # Non-streaming response
    text = await generate_text(request)
    return ChatResponse(
        id="chatcmpl-001",
        choices=[{
            "index": 0,
            "message": {"role": "assistant", "content": text},
            "finish_reason": "stop"
        }],
        usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    )

async def generate_stream(request: ChatRequest):
    """Yield SSE-formatted chunks as the model generates tokens."""
    async for token in model_generate(request):  # Your model inference here
        chunk = {
            "choices": [{"index": 0, "delta": {"content": token}}]
        }
        yield f"data: {json.dumps(chunk)}\n\n"
    yield "data: [DONE]\n\n"

@app.get("/health")
async def health():
    return {"status": "ok"}
```

#### SSE Streaming with sse-starlette

For more robust SSE support (automatic keepalives, proper event formatting):

```bash
pip install sse-starlette
```

```python
from sse_starlette.sse import EventSourceResponse

@app.post("/v1/chat/completions")
async def chat_completions(request: ChatRequest):
    if request.stream:
        return EventSourceResponse(generate_stream(request))
    # ...
```

- sse-starlette: https://github.com/sysid/sse-starlette

#### Connecting FastAPI to a Local Model via Ollama

A common development pattern is to use FastAPI as a thin API layer over Ollama:

```python
import httpx
from fastapi import FastAPI
from fastapi.responses import StreamingResponse

app = FastAPI()
OLLAMA_URL = "http://localhost:11434"

@app.post("/v1/chat/completions")
async def chat(request: dict):
    async with httpx.AsyncClient() as client:
        response = await client.post(
            f"{OLLAMA_URL}/v1/chat/completions",
            json=request,
            timeout=120.0
        )
        return response.json()
```

### OpenAI-Compatible API Patterns

The OpenAI API has become the lingua franca of LLM APIs. Key endpoints to implement for compatibility:

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat/completions` | Chat-based generation (primary endpoint) |
| `POST /v1/completions` | Raw text completion (legacy but still used) |
| `GET /v1/models` | List available models |
| `POST /v1/embeddings` | Text embeddings (if needed) |

The `messages` array format with roles (`system`, `user`, `assistant`) is the core abstraction. For the Storyteller app, the system message defines the storytelling persona, and the conversation history enables multi-turn story development.

---

## 4. Frontend Options

### Gradio -- Quick Demos and Prototyping

Gradio is the fastest way to get a working chat UI in front of users. A complete chatbot interface can be built in under 10 lines of Python.

**Strengths:**
- Instant prototyping -- minutes from model to UI
- Built-in `gr.ChatInterface` for chat applications
- Supports streaming, multimodal inputs (images, audio), and thinking/reasoning display
- Shareable public links (`share=True`)
- Native integration with HuggingFace Spaces (free hosting)
- Can connect to any OpenAI-compatible endpoint with `gr.load_chat()`

**Quick Storyteller demo:**
```python
import gradio as gr
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")

def storyteller(message, history):
    messages = [{"role": "system", "content": "You are a creative storyteller. Write vivid, engaging stories."}]
    for user_msg, bot_msg in history:
        messages.append({"role": "user", "content": user_msg})
        messages.append({"role": "assistant", "content": bot_msg})
    messages.append({"role": "user", "content": message})

    response = client.chat.completions.create(
        model="storyteller-v1",
        messages=messages,
        stream=True
    )
    partial = ""
    for chunk in response:
        if chunk.choices[0].delta.content:
            partial += chunk.choices[0].delta.content
            yield partial

demo = gr.ChatInterface(
    storyteller,
    title="Storyteller AI",
    description="Tell me what kind of story you'd like to hear!",
    examples=["A mystery set in ancient Egypt", "A sci-fi tale about first contact"],
)
demo.launch()
```

**One-liner for OpenAI-compatible servers:**
```python
import gradio as gr
gr.load_chat("http://localhost:8000", title="Storyteller AI").launch()
```

- Gradio documentation: https://www.gradio.app/docs
- ChatInterface docs: https://www.gradio.app/docs/gradio/chatinterface
- Chatbot component: https://www.gradio.app/docs/gradio/chatbot
- Creating a chatbot fast: https://www.gradio.app/guides/creating-a-chatbot-fast
- HuggingFace Spaces (free hosting): https://huggingface.co/spaces

### Streamlit -- Data-Rich Applications

Streamlit is better suited when your Storyteller app needs data visualization, parameter tuning, or dashboard-like features alongside the chat interface.

**Strengths:**
- Excellent for data-heavy apps (story analytics, model comparison dashboards)
- `st.chat_message` and `st.chat_input` for chat interfaces
- Built-in charting, tables, and interactive widgets
- Easy state management with `st.session_state`
- Streamlit Community Cloud for free hosting

**When to use over Gradio:** When you want to build a more complex app with sidebars for story settings (genre, length, style), visualization of token probabilities, or A/B comparison of different model versions.

```python
import streamlit as st
from openai import OpenAI

st.title("Storyteller AI")

client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")

# Sidebar for story settings
genre = st.sidebar.selectbox("Genre", ["Fantasy", "Sci-Fi", "Mystery", "Romance"])
temperature = st.sidebar.slider("Creativity", 0.0, 2.0, 0.8)

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("What story shall I tell?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        stream = client.chat.completions.create(
            model="storyteller-v1",
            messages=[
                {"role": "system", "content": f"Write a {genre} story."},
                *st.session_state.messages
            ],
            temperature=temperature,
            stream=True,
        )
        response = st.write_stream(stream)
    st.session_state.messages.append({"role": "assistant", "content": response})
```

- Streamlit documentation: https://docs.streamlit.io
- Streamlit chat elements: https://docs.streamlit.io/develop/api-reference/chat
- Streamlit Community Cloud: https://streamlit.io/cloud

### React -- Production Frontend

For a production-quality Storyteller web app (the actual ChatGPT-like experience), React (or Next.js) is the standard choice.

**Strengths:**
- Full control over UI/UX
- Component-based architecture for complex interfaces
- Rich ecosystem (markdown rendering, syntax highlighting, animations)
- Server-side rendering with Next.js for SEO and performance
- Vercel AI SDK for streaming LLM responses

**Key libraries for an LLM chat frontend:**
- `ai` (Vercel AI SDK) -- streaming helpers, React hooks for chat: https://sdk.vercel.ai/docs
- `react-markdown` -- rendering markdown in story responses
- `highlight.js` or `prism.js` -- code highlighting if stories contain code
- `framer-motion` -- smooth animations for token streaming

**Consuming an SSE stream in React:**
```javascript
// Using Vercel AI SDK
import { useChat } from 'ai/react';

export default function StorytellerChat() {
  const { messages, input, handleInputChange, handleSubmit, isLoading } = useChat({
    api: '/api/chat',  // Your FastAPI backend
  });

  return (
    <div>
      {messages.map(m => (
        <div key={m.id} className={m.role === 'user' ? 'user-msg' : 'bot-msg'}>
          {m.content}
        </div>
      ))}
      <form onSubmit={handleSubmit}>
        <input value={input} onChange={handleInputChange} placeholder="Tell me a story..." />
        <button type="submit" disabled={isLoading}>Send</button>
      </form>
    </div>
  );
}
```

**Manual SSE consumption:**
```javascript
async function streamChat(prompt) {
  const response = await fetch('/v1/chat/completions', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      model: 'storyteller-v1',
      messages: [{ role: 'user', content: prompt }],
      stream: true,
    }),
  });

  const reader = response.body.getReader();
  const decoder = new TextDecoder();

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    const text = decoder.decode(value);
    // Parse SSE lines: "data: {...}\n\n"
    for (const line of text.split('\n')) {
      if (line.startsWith('data: ') && line !== 'data: [DONE]') {
        const chunk = JSON.parse(line.slice(6));
        const token = chunk.choices[0]?.delta?.content;
        if (token) appendToDisplay(token);
      }
    }
  }
}
```

### Open WebUI -- Drop-In ChatGPT Clone

Open WebUI is a self-hosted, open-source frontend that provides a complete ChatGPT-like experience out of the box.

**Strengths:**
- Full ChatGPT-like UI with chat history, conversation management
- Connects to any OpenAI-compatible API (vLLM, Ollama, etc.)
- Role-based access control, user management
- Tool/function calling, web search, code execution
- Document upload and RAG capabilities
- Docker deployment

**Quick start with Ollama:**
```bash
docker run -d -p 3000:8080 \
  --add-host=host.docker.internal:host-gateway \
  -e OLLAMA_BASE_URL=http://host.docker.internal:11434 \
  --name open-webui \
  ghcr.io/open-webui/open-webui:main
```

**When to use:** When you want a complete ChatGPT-like interface without building a frontend from scratch. Excellent for internal team use or as a starting point to customize.

- GitHub: https://github.com/open-webui/open-webui
- Documentation: https://docs.openwebui.com

---

## 5. Application Frameworks

These frameworks add structure on top of raw LLM API calls -- useful when the Storyteller app needs features like retrieval-augmented generation (pulling from a story knowledge base), multi-step reasoning, or agent-like behavior.

### LangChain

**General-purpose LLM application framework focused on orchestration.**

LangChain provides abstractions for chaining LLM calls, tool use, memory, and retrieval. It is the most widely adopted LLM application framework.

**Relevant features for Storyteller:**
- **Chains:** Compose multiple LLM calls (e.g., generate outline -> expand each section -> refine)
- **Memory:** Conversation memory for multi-turn story development
- **Retrieval:** Pull from a story knowledge base or style guide
- **Agents:** LLM-driven decision-making (choose story direction, select tools)
- **LangGraph:** Graph-based orchestration for complex multi-step workflows
- **LangServe:** Deploy LangChain chains as REST APIs
- **LangSmith:** Observability, tracing, and evaluation platform

**Example -- Story generation chain:**
```python
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

llm = ChatOpenAI(
    base_url="http://localhost:8000/v1",
    model="storyteller-v1",
    temperature=0.8,
)

outline_prompt = ChatPromptTemplate.from_messages([
    ("system", "Create a brief 3-act story outline."),
    ("user", "Genre: {genre}. Premise: {premise}"),
])

expand_prompt = ChatPromptTemplate.from_messages([
    ("system", "Expand this outline into a full story."),
    ("user", "{outline}"),
])

# Chain: generate outline, then expand
outline_chain = outline_prompt | llm | StrOutputParser()
story_chain = expand_prompt | llm | StrOutputParser()

# Run
outline = outline_chain.invoke({"genre": "fantasy", "premise": "A baker discovers magic"})
story = story_chain.invoke({"outline": outline})
```

- LangChain docs: https://python.langchain.com/docs/introduction/
- LangChain GitHub: https://github.com/langchain-ai/langchain
- LangGraph: https://langchain-ai.github.io/langgraph/
- LangSmith: https://smith.langchain.com

### LlamaIndex

**Specialized for retrieval-augmented generation (RAG) over your own data.**

LlamaIndex excels at connecting LLMs to external data sources -- building knowledge bases from documents, structured data, and APIs.

**Relevant features for Storyteller:**
- **Data connectors:** Ingest story references, world-building documents, character sheets
- **Index types:** Vector stores, keyword indexes, knowledge graphs for story elements
- **Query engines:** Natural language queries over your story universe
- **Response synthesis:** Combine retrieved context with generation
- **Agents:** Data-aware agents that can search story databases

**When to use:** When the Storyteller needs to reference a corpus of existing stories, maintain world consistency, or implement a "story bible" that the model can query during generation.

- LlamaIndex docs: https://docs.llamaindex.ai/en/stable/
- LlamaIndex GitHub: https://github.com/run-llama/llama_index

### When to Use (and Not Use) These Frameworks

**Use LangChain/LlamaIndex when:**
- Multi-step generation pipelines (outline -> draft -> refine -> illustrate)
- RAG over story knowledge bases
- Agent-like behavior (model decides what tool to use)
- You need observability and tracing for complex chains

**Skip them when:**
- Simple request-response chat (just use the OpenAI client directly)
- You want full control and minimal abstraction
- Performance is critical (frameworks add overhead: ~10ms for LangChain vs ~6ms for direct calls)

For a Storyteller MVP, direct OpenAI client calls are sufficient. Add LangChain/LlamaIndex when you need multi-step pipelines or RAG features.

---

## 6. Production Concerns

### Rate Limiting

Protect your GPU resources and ensure fair access:

```python
from fastapi import FastAPI, Request
from slowapi import Limiter
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)
app = FastAPI()

@app.post("/v1/chat/completions")
@limiter.limit("10/minute")  # 10 requests per minute per IP
async def chat_completions(request: Request, body: ChatRequest):
    # ...
```

**Strategies:**
- Per-user token budgets (track `usage.total_tokens` per user per day)
- Per-IP rate limits for unauthenticated access
- Queue-based systems for burst handling (Redis + Celery)
- Token bucket or sliding window algorithms

### Authentication

```python
from fastapi import Depends, HTTPException
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

security = HTTPBearer()

@app.post("/v1/chat/completions")
async def chat_completions(
    request: ChatRequest,
    credentials: HTTPAuthorizationCredentials = Depends(security)
):
    if not verify_api_key(credentials.credentials):
        raise HTTPException(status_code=401, detail="Invalid API key")
    # ...
```

**Options:**
- API keys (simplest, sufficient for many use cases)
- JWT tokens (for user-specific sessions and permissions)
- OAuth2 (for integration with existing identity providers)

### Monitoring and Observability

**Metrics to track:**
- **Latency:** Time to first token (TTFT), inter-token latency (ITL), total generation time
- **Throughput:** Requests per second, tokens per second
- **GPU utilization:** Memory usage, compute utilization
- **Error rates:** Timeouts, OOM errors, malformed requests
- **Queue depth:** How many requests are waiting

**Tools:**
- **Prometheus + Grafana:** Industry standard for metrics and dashboards
  - Prometheus: https://prometheus.io
  - Grafana: https://grafana.com
- **OpenTelemetry:** Distributed tracing for request flows
  - https://opentelemetry.io
- **vLLM built-in metrics:** Exposes Prometheus metrics at `/metrics`
- **LangSmith:** Tracing for LangChain-based applications

**Basic Prometheus integration:**
```python
from prometheus_client import Counter, Histogram, generate_latest
from fastapi.responses import PlainTextResponse

REQUEST_COUNT = Counter("requests_total", "Total requests", ["endpoint", "status"])
LATENCY = Histogram("request_latency_seconds", "Request latency", ["endpoint"])
TOKENS_GENERATED = Counter("tokens_generated_total", "Total tokens generated")

@app.get("/metrics")
async def metrics():
    return PlainTextResponse(generate_latest())
```

### Docker Containerization

Docker is essential for reproducible, portable LLM deployments.

**Dockerfile for a FastAPI LLM server:**
```dockerfile
FROM python:3.12-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Health check
HEALTHCHECK --interval=30s --timeout=5s \
  CMD curl -f http://localhost:8000/health || exit 1

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

**Docker Compose for full stack (API + vLLM + frontend):**
```yaml
version: '3.8'
services:
  vllm:
    image: vllm/vllm-openai:latest
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    command: >
      --model meta-llama/Llama-3.1-8B-Instruct
      --max-model-len 4096
    ports:
      - "8000:8000"

  api:
    build: ./api
    environment:
      - VLLM_URL=http://vllm:8000
    ports:
      - "8001:8000"
    depends_on:
      - vllm

  frontend:
    build: ./frontend
    ports:
      - "3000:3000"
    depends_on:
      - api
```

**Best practices for ML Docker images:**
- Use multi-stage builds to keep images small
- Pin dependency versions for reproducibility
- Use NVIDIA Container Toolkit for GPU access: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/
- Scan images for vulnerabilities with Trivy or Docker Scout
- Separate model weights from application code (mount as volumes)
- Use `.dockerignore` to exclude model checkpoints and datasets from the build context

- Docker documentation: https://docs.docker.com
- Docker for ML guide: https://machinelearningmastery.com/the-complete-guide-to-docker-for-machine-learning-engineers/
- NVIDIA Container Toolkit: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/

---

## 7. Storyteller App Architecture

### Connecting to the Course

The Storyteller is the end goal of LLM101n -- a web app that generates creative stories. This chapter brings together:

- **Chapters 1-5:** The transformer model architecture
- **Chapters 6-7:** Tokenization and training optimization
- **Chapters 8-10:** Efficient training on GPUs
- **Chapter 11:** Training data (story datasets)
- **Chapters 12-13:** Inference optimization (KV-cache, quantization) -- directly used by the serving framework
- **Chapters 14-15:** Finetuning for storytelling behavior (SFT, RLHF)
- **Chapter 16 (this):** Serving the model and building the web app
- **Chapter 17:** Multimodal -- adding illustration generation to stories

### MVP Architecture (Start Here)

The simplest viable Storyteller:

```
┌─────────────┐     HTTP/SSE      ┌──────────────┐     HTTP      ┌──────────┐
│   Browser    │ ◄──────────────► │  FastAPI API  │ ◄──────────► │  Ollama  │
│  (Gradio)    │                  │   Server      │              │  (local) │
└─────────────┘                   └──────────────┘              └──────────┘
```

**Components:**
1. **Ollama** running a finetuned storytelling model locally
2. **FastAPI** server implementing the OpenAI-compatible API with story-specific system prompts
3. **Gradio** frontend for the chat interface

**This gets you a working demo in under an hour.**

### Intermediate Architecture (Story Refinement)

Adding story quality through multi-step generation:

```
┌─────────────┐      ┌─────────────────────────────────────┐      ┌──────────┐
│   Browser    │      │         FastAPI API Server           │      │   vLLM   │
│  (Streamlit) │◄────►│                                     │◄────►│  Server  │
└─────────────┘      │  1. Outline generation               │      └──────────┘
                     │  2. Story expansion                  │
                     │  3. Consistency check                │
                     │  4. Style refinement                 │
                     └─────────────────────────────────────┘
```

**Story refinement pipeline:**
```python
async def generate_story(premise: str, genre: str) -> AsyncIterator[str]:
    """Multi-step story generation with streaming."""

    # Step 1: Generate outline
    outline = await llm_call(
        system="Create a concise 3-act story outline.",
        user=f"Genre: {genre}. Premise: {premise}",
        temperature=0.9,
    )

    # Step 2: Expand into full story (streamed to user)
    async for token in llm_stream(
        system="Expand this outline into a vivid, engaging story. "
               "Include dialogue, sensory details, and emotional depth.",
        user=outline,
        temperature=0.8,
    ):
        yield token

    # Step 3 (optional): Post-generation refinement
    # Could run in background for "polished version"
```

### Production Architecture (With Illustration)

The full Storyteller vision, connecting to Chapter 17 (Multimodal):

```
                    ┌──────────────────────────────────────────────┐
                    │              Load Balancer (nginx)            │
                    └──────────────┬───────────────────────────────┘
                                   │
                    ┌──────────────▼───────────────────────────────┐
                    │           FastAPI Application Server          │
                    │                                              │
                    │  ┌─────────────┐  ┌───────────────────────┐  │
                    │  │ Story       │  │ Illustration          │  │
                    │  │ Generation  │  │ Pipeline              │  │
                    │  │ Pipeline    │  │ (Ch17 connection)     │  │
                    │  └──────┬──────┘  └───────────┬───────────┘  │
                    │         │                     │              │
                    └─────────┼─────────────────────┼──────────────┘
                              │                     │
                    ┌─────────▼─────────┐ ┌────────▼────────────┐
                    │   vLLM Cluster    │ │  Image Generation   │
                    │   (text LLM)      │ │  (Diffusion model)  │
                    │                   │ │  (VQVAE / DiT)      │
                    └───────────────────┘ └─────────────────────┘
                              │                     │
                    ┌─────────▼─────────────────────▼──────────────┐
                    │              GPU Pool                         │
                    │  (shared or dedicated per model)              │
                    └──────────────────────────────────────────────┘
                              │
                    ┌─────────▼───────────────────────────────────┐
                    │  Supporting Services                         │
                    │  ┌──────────┐ ┌──────────┐ ┌─────────────┐  │
                    │  │ Redis    │ │ Postgres │ │ Object      │  │
                    │  │ (cache,  │ │ (users,  │ │ Storage     │  │
                    │  │  queue)  │ │  stories)│ │ (images)    │  │
                    │  └──────────┘ └──────────┘ └─────────────┘  │
                    └─────────────────────────────────────────────┘
```

**Full feature set:**
- Text generation with streaming
- Multi-step story refinement (outline -> expand -> polish)
- Illustration generation for story scenes (Chapter 17)
- User accounts and story history
- Story sharing and collaboration
- Rate limiting and usage tracking
- Monitoring and alerting

### The Illustration Connection (Chapter 17 Preview)

The Storyteller's killer feature is generating illustrations for stories. The pipeline:

1. **Story generation** (text LLM) produces a story with scene descriptions
2. **Scene extraction** (text LLM or rule-based) identifies key visual moments
3. **Prompt generation** (text LLM) creates image generation prompts from scene descriptions
4. **Image generation** (diffusion model -- VQVAE, diffusion transformer from Ch17) produces illustrations
5. **Layout** (frontend) assembles the illustrated story

```python
async def generate_illustrated_story(premise: str):
    # Generate the story
    story = await generate_story(premise)

    # Extract scenes worth illustrating
    scenes = await extract_key_scenes(story)  # LLM call

    # Generate illustration prompts
    for scene in scenes:
        image_prompt = await generate_image_prompt(scene)  # LLM call
        image = await generate_image(image_prompt)          # Diffusion model
        yield {"type": "illustration", "image": image, "caption": scene}
```

### From MVP to Production: Migration Path

| Stage | Frontend | API | Model Serving | Timeline |
|---|---|---|---|---|
| **1. Prototype** | Gradio | Direct Ollama | Ollama (local) | Day 1 |
| **2. Demo** | Gradio | FastAPI | Ollama or vLLM (local) | Week 1 |
| **3. Beta** | Streamlit or React | FastAPI + auth | vLLM (single GPU) | Month 1 |
| **4. Production** | React/Next.js | FastAPI + rate limiting + monitoring | vLLM cluster or hosted API | Month 2+ |
| **5. Full Vision** | React + illustration gallery | FastAPI + LangChain pipelines | vLLM + image model | Ongoing |

---

## 8. Cost of Serving and Latency Optimization

### Cost Overview

LLM inference costs have dropped dramatically -- roughly **10x per year** for equivalent performance:

| Model tier | 2023 cost/M tokens | 2025 cost/M tokens | 2026 cost/M tokens |
|---|---|---|---|
| GPT-4 class | ~$60 | ~$2.50 (GPT-4o) | ~$2.50 (GPT-4o) |
| GPT-3.5 class | ~$2 | ~$0.15 (GPT-4o-mini) | ~$0.15 (GPT-4o-mini) |
| Open-source (hosted) | N/A | ~$0.20-0.60 | ~$0.10-0.30 |
| Self-hosted (7B, GPU cloud) | Varies | ~$0.01-0.05 | ~$0.01-0.03 |

**Self-hosting cost breakdown (approximate, 2025-2026):**

| GPU | Cloud cost/hr | Provider | Good for |
|---|---|---|---|
| NVIDIA H100 (80GB) | $1.50-3.90 | RunPod, AWS, Lambda | 70B models, high throughput |
| NVIDIA A100 (80GB) | $1.00-2.50 | Various | 30-70B models |
| NVIDIA L4 (24GB) | $0.30-0.50 | GCP, RunPod | 7-13B models |
| NVIDIA T4 (16GB) | $0.20-0.40 | AWS, GCP | Small models, low cost |
| Consumer RTX 4090 (24GB) | Owned ($1,600) | Local | Development, small-scale |

**Key insight:** For a Storyteller app serving a few hundred users, a single L4 or T4 running a quantized 7-8B model can handle the load at $200-400/month. For development, Ollama on a consumer GPU is free.

### Latency Optimization Techniques

**Time to First Token (TTFT):** The delay before the first token appears. Users notice this most.

**Inter-Token Latency (ITL):** Time between successive tokens. Determines perceived "typing speed."

#### Optimization Hierarchy (Most to Least Impact)

1. **Quantization** (Chapter 13)
   - INT4/INT8 quantization reduces memory footprint by 2-4x
   - Enables larger batch sizes and faster memory reads
   - Minimal quality loss with modern quantization methods (GPTQ, AWQ, GGUF)
   - **Impact:** 30-50% cost reduction, 20-40% latency improvement

2. **KV Cache Optimization** (Chapter 12)
   - PagedAttention (vLLM) eliminates memory fragmentation
   - Prefix caching reuses KV cache for common system prompts
   - KV cache quantization (FP8, INT8) doubles effective cache size
   - **Impact:** 2-3x throughput improvement

3. **Continuous Batching**
   - Enabled by default in vLLM, TGI, TensorRT-LLM
   - **Impact:** Up to 23x throughput vs naive batching

4. **Speculative Decoding**
   - Use a small "draft" model to predict multiple tokens, verify with the main model
   - Example: Llama 3.2 1B drafts for Llama 3.1 70B achieves 2.3x speedup
   - Reduces latency without changing output quality
   - **Impact:** 1.5-2.5x latency reduction

5. **Prefill-Decode Disaggregation**
   - Run prefill (compute-bound) and decode (memory-bound) on separate GPU pools
   - Each pool optimized for its workload
   - **Impact:** Better resource utilization at scale

6. **Model Selection**
   - Smaller models are faster: 7B vs 70B is roughly 10x difference in latency
   - For a Storyteller app, a well-finetuned 7-8B model often produces excellent stories
   - Consider: Llama 3.1 8B, Mistral 7B, Qwen 2.5 7B as base models

**Practical latency targets for a Storyteller app:**
- TTFT: < 500ms (users start reading immediately)
- ITL: < 50ms (~20 tokens/second, comfortable reading speed)
- Total generation for 500 tokens: < 30 seconds

### NVIDIA Blog on Inference Optimization

Comprehensive technical reference covering all major optimization techniques:
- https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/

---

## 9. Open-Source vs Hosted APIs

### Decision Framework

| Factor | Self-Hosted Open-Source | Hosted API (OpenAI, Anthropic, etc.) |
|---|---|---|
| **Cost at low volume** | Higher (GPU rental minimum) | Lower (pay per token) |
| **Cost at high volume** | Much lower | Higher (per-token adds up) |
| **Latency control** | Full control | Dependent on provider |
| **Data privacy** | Complete (data never leaves your infra) | Data sent to third party |
| **Customization** | Full (finetune, modify, chain) | Limited to API parameters |
| **Reliability** | You manage uptime | Provider manages uptime |
| **Scaling** | You manage scaling | Auto-scales (mostly) |
| **Setup effort** | Significant | Minimal |
| **Model quality** | Good (Llama, Mistral, Qwen) | Best (GPT-4, Claude) |

### Hybrid Approach (Recommended for Storyteller)

The pragmatic path:

1. **Development:** Use a hosted API (OpenAI, Anthropic) or local Ollama for rapid iteration
2. **Prototype/demo:** Ollama or hosted API + Gradio
3. **Beta with users:** Self-hosted vLLM with your finetuned model (full control, lower cost at scale)
4. **Production:** Self-hosted for core generation, hosted API as fallback for traffic spikes

```python
import os
from openai import OpenAI

# Same code works with any OpenAI-compatible backend
client = OpenAI(
    base_url=os.getenv("LLM_API_URL", "http://localhost:8000/v1"),
    api_key=os.getenv("LLM_API_KEY", "unused"),
)
```

By using the OpenAI-compatible API pattern, switching between self-hosted and hosted is a configuration change, not a code change.

### Hosted API Providers (Quick Reference)

| Provider | Notable Models | Pricing (approx/M tokens) | URL |
|---|---|---|---|
| OpenAI | GPT-4o, GPT-4o-mini | $2.50 / $0.15 | https://platform.openai.com |
| Anthropic | Claude 3.5 Sonnet | $3.00 | https://www.anthropic.com/api |
| Google | Gemini 1.5 Pro | $1.25 | https://ai.google.dev |
| Together AI | Open-source models | $0.20-0.90 | https://www.together.ai |
| Groq | Ultra-fast inference | $0.05-0.50 | https://groq.com |
| Fireworks AI | Open-source, fast | $0.20-0.90 | https://fireworks.ai |

### Serverless GPU Providers (For Self-Hosting)

When you want to run your own model without managing infrastructure 24/7:

| Provider | GPU Options | Pricing (approx) | URL |
|---|---|---|---|
| RunPod | H100, A100, L4, T4 | $0.20-3.90/hr | https://www.runpod.io |
| Modal | H100, A100, L4, T4 | Pay per second | https://modal.com |
| Replicate | Various | Per prediction | https://replicate.com |
| Beam | Various | Per second | https://beam.cloud |
| Baseten | H100, A100, T4 | Per second | https://www.baseten.co |

**Scale-to-zero:** Most serverless GPU providers can scale to zero when there are no requests, meaning you pay nothing during idle time. This is ideal for development and low-traffic periods, though cold starts (30-120 seconds to load model weights) are a trade-off.

---

## 10. Key Resources

### Serving Frameworks

| Resource | URL |
|---|---|
| vLLM Documentation | https://docs.vllm.ai/en/latest/ |
| vLLM GitHub | https://github.com/vllm-project/vllm |
| HuggingFace TGI Docs | https://huggingface.co/docs/text-generation-inference/en/index |
| HuggingFace TGI GitHub | https://github.com/huggingface/text-generation-inference |
| NVIDIA TensorRT-LLM | https://github.com/NVIDIA/TensorRT-LLM |
| NVIDIA Triton Server | https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/getting_started/trtllm_user_guide.html |
| Ollama | https://ollama.com |
| Ollama GitHub | https://github.com/ollama/ollama |
| Ollama API Docs | https://github.com/ollama/ollama/blob/main/docs/api.md |

### API Development

| Resource | URL |
|---|---|
| FastAPI Documentation | https://fastapi.tiangolo.com |
| FastAPI GitHub | https://github.com/fastapi/fastapi |
| OpenAI API Reference | https://platform.openai.com/docs/api-reference/chat |
| sse-starlette (SSE for FastAPI) | https://github.com/sysid/sse-starlette |
| Uvicorn (ASGI server) | https://www.uvicorn.org |
| Pydantic (data validation) | https://docs.pydantic.dev |

### Frontend

| Resource | URL |
|---|---|
| Gradio Documentation | https://www.gradio.app/docs |
| Gradio ChatInterface | https://www.gradio.app/docs/gradio/chatinterface |
| Gradio Chatbot Examples | https://www.gradio.app/guides/creating-a-chatbot-fast |
| Streamlit Documentation | https://docs.streamlit.io |
| Streamlit Chat Elements | https://docs.streamlit.io/develop/api-reference/chat |
| Vercel AI SDK (React) | https://sdk.vercel.ai/docs |
| Open WebUI | https://github.com/open-webui/open-webui |
| HuggingFace Spaces (free hosting) | https://huggingface.co/spaces |

### Application Frameworks

| Resource | URL |
|---|---|
| LangChain Documentation | https://python.langchain.com/docs/introduction/ |
| LangChain GitHub | https://github.com/langchain-ai/langchain |
| LangGraph (multi-step workflows) | https://langchain-ai.github.io/langgraph/ |
| LlamaIndex Documentation | https://docs.llamaindex.ai/en/stable/ |
| LlamaIndex GitHub | https://github.com/run-llama/llama_index |

### Docker and Deployment

| Resource | URL |
|---|---|
| Docker Documentation | https://docs.docker.com |
| Docker for ML Engineers | https://machinelearningmastery.com/the-complete-guide-to-docker-for-machine-learning-engineers/ |
| NVIDIA Container Toolkit | https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/ |
| Docker Compose Docs | https://docs.docker.com/compose/ |

### Cloud Deployment

| Resource | URL |
|---|---|
| AWS SageMaker (ML hosting) | https://aws.amazon.com/sagemaker/ |
| AWS EC2 GPU Instances | https://aws.amazon.com/ec2/instance-types/p5/ |
| Google Cloud Vertex AI | https://cloud.google.com/vertex-ai |
| Google Cloud GPUs | https://cloud.google.com/gpu |
| Azure Machine Learning | https://azure.microsoft.com/en-us/products/machine-learning/ |
| RunPod (serverless GPU) | https://www.runpod.io |
| Modal (serverless GPU) | https://modal.com |
| Replicate (model hosting) | https://replicate.com |
| Together AI (inference API) | https://www.together.ai |
| HuggingFace Inference Endpoints | https://huggingface.co/inference-endpoints |

### Monitoring and Observability

| Resource | URL |
|---|---|
| Prometheus | https://prometheus.io |
| Grafana | https://grafana.com |
| OpenTelemetry | https://opentelemetry.io |
| LangSmith (LLM tracing) | https://smith.langchain.com |

### Inference Optimization

| Resource | URL |
|---|---|
| NVIDIA: Mastering LLM Inference Optimization | https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/ |
| Anyscale: Continuous Batching | https://www.anyscale.com/blog/continuous-batching-llm-inference |
| BentoML: LLM Inference Handbook | https://bentoml.com/llm/inference-optimization/static-dynamic-continuous-batching |
| NVIDIA: LLM Inference Cost Benchmarking | https://developer.nvidia.com/blog/llm-inference-benchmarking-how-much-does-your-llm-inference-cost/ |
| a16z: LLMflation (cost trends) | https://a16z.com/llmflation-llm-inference-cost/ |

---

## Summary

The deployment chapter closes the loop on the LLM101n course. The key insight is that modern tooling has made LLM deployment dramatically more accessible:

1. **Serving** is handled by vLLM or Ollama -- you do not need to write CUDA kernels for inference
2. **The OpenAI API format** is a universal interface -- build to it and you can swap backends freely
3. **Streaming via SSE** over FastAPI gives users the real-time experience they expect
4. **Gradio** gets you a working demo in minutes; **React** gets you a production app
5. **Docker** makes deployment reproducible across environments
6. **Costs are falling fast** -- self-hosted serving on a single GPU can be surprisingly affordable

For the Storyteller AI, the recommended path is:
- **Start** with Ollama + Gradio (prototype in an afternoon)
- **Iterate** with FastAPI + vLLM (proper API, better performance)
- **Ship** with React frontend + Docker Compose + monitoring (production-ready)
- **Enhance** with illustration generation (Chapter 17) for the full vision
