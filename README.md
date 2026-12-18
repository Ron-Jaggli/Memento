# Memento: Fine-tuning LLM Agents **without** Fine-tuning LLMs

> A memory-based, continual-learning framework that helps LLM agents improve from experience **without** updating model weights.

<p align="center">
  <b>Planner–Executor Architecture</b> • <b>Case-Based Reasoning</b> • <b>MCP Tooling</b> • <b>Memory-Augmented Learning</b>
</p>

---

<table>
  <tr>
    <td align="center" width="50%">
      <img src="Figure/f1_val_test.jpg" width="90%"/>
      <br/>
      <sub><b>Memento vs. Baselines on GAIA validation and test sets.</b></sub>
    </td>
    <td align="center" width="50%">
      <img src="Figure/f1_tasks.jpg" width="90%"/>
      <br/>
      <sub><b>Ablation study of Memento across benchmarks.</b></sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="Figure/f1_iteration.jpg" width="90%"/>
      <br/>
      <sub><b>Continual learning curves across memory designs.</b></sub>
    </td>
    <td align="center" width="50%">
      <img src="Figure/f1_ood.jpg" width="90%"/>
      <br/>
      <sub><b>Memento’s accuracy improvement on OOD datasets.</b></sub>
    </td>
  </tr>
</table>

## 📰 News
- [2025.10.05] We’re excited to announce that our parametric Case-Based Reasoning inference code is now officially open-sourced! 🎉
- [2025.09.05] We’ve added support to deploy a local LLM as the executor using vLLM, please see client/agent_local_server.py. 🎉
- [2025.09.03] We’ve set up a WeChat group to make it easier to collaborate and exchange ideas on this project. Welcome to join the Group to share your thoughts, ask questions, or contribute your ideas! 🔥 🔥 🔥 [Join our WeChat Group Now!](Figure/wechat.jpg)
- [2025.08.30] We’re excited to announce that our no-parametric Case-Based Reasoning inference code is now officially open-sourced! 🎉
- [2025.08.28] We’ve created a Discord server to make discussions and collaboration around this project easier. Feel free to join and share your thoughts, ask questions, or contribute ideas! 🔥 🔥 🔥 [Join our Discord!](https://discord.gg/y4FP2EDXyX)
- [2025.08.27] Thanks for your interest in our work! We’ll release our CBR code next week and our Parametric Memory code next month. We’ll keep updating on our further development.
- [2025.08.27] We add a new Crawler MCP in ```server/ai_crawler.py``` for web crawling and query-aware content compression to reduce token cost.
- [2025.08.26] We add the SerpAPI (https://serpapi.com/search-api) MCP tool to help you avoid using the search Docker and speed up development.

## 🔥 Key Features

- **No LLM weight updates.** Memento reframes continual learning as **memory-based online reinforcement learning** over a **memory-augmented MDP**. A neural **case-selection policy** guides actions; experiences are stored and reused via efficient Read/Write operations.
- **Two-stage planner–executor loop.** A CBR-driven **Planner** decomposes tasks and retrieves relevant cases; an **Executor** runs each subtask as an MCP client, orchestrating tools and writing back outcomes.
- **Comprehensive tool ecosystem.** Built-in support for web search, document processing, code execution, image/video analysis, and more through a unified MCP interface.
- **Strong benchmark performance.** Achieves competitive results across GAIA, DeepResearcher, SimpleQA, and HLE benchmarks.

---

## 🧠 Core Concept

**Learn from experiences, not gradients.** Memento logs successful & failed trajectories into a **Case Bank** and **retrieves by value** to steer planning and execution—enabling low-cost, transferable, and online continual learning.

---

## 🏗️ Architecture

### Core Components

- **Meta-Planner**: Breaks down high-level queries into executable subtasks using GPT-4.1
- **Executor**: Executes individual subtasks using o3 or other models via MCP tools
- **Case Memory**: Stores final-step tuples **(s_T, a_T, r_T)** for experience replay
- **MCP Tool Layer**: Unified interface for external tools and services

### Tool Ecosystem

- **Web Research**: Live search and controlled crawling via SearxNG
- **Document Processing**: Multi-format support (PDF, Office, images, audio, video)
- **Code Execution**: Sandboxed Python workspace with security controls
- **Data Analysis**: Excel processing, mathematical computations
- **Media Analysis**: Image captioning, video narration, audio transcription

---

## 🚀 Quick Start

### Install (Arch Linux)

```bash
git clone https://github.com/Agent-on-the-Fly/Memento && cd Memento
./install.sh            # uv, ffmpeg, Ollama (CUDA/ROCm auto-detected), venv, `memento` on your PATH
```

`install.sh` uses `uv`, which downloads its own Python 3.12. Arch's system Python (3.14) is too new for some of the wheels. Options: `--no-ollama`, `--crawl` (headless-browser crawler), `--memory` (torch, for the parametric-memory research scripts).

On other distros: install `uv` and `ffmpeg`, then run `uv sync && ln -s "$PWD/.venv/bin/memento" ~/.local/bin/`.

### Usage

The first flag picks the **provider**. Its argument is the **model**:

```bash
memento --ollama qwen3:8b "what is the population of the capital of Peru?"
memento --ollama                         # interactive chat with the default model (qwen3:8b)
memento --groq llama-3.3-70b-versatile "..."
memento --openrouter deepseek/deepseek-chat-v3.1 "..."
memento --openai gpt-4.1 -f report.pdf "summarise the key findings"
memento --vllm                           # uses whatever model the vLLM server is serving
memento --custom my-model --base-url http://gpu-box:9000/v1
```

| Flag | What it is |
|---|---|
| `--ollama` `--vllm` `--llamacpp` `--lmstudio` | Local open-source models (no API key) |
| `--openrouter` `--groq` `--together` `--deepseek` `--mistral` | Hosted open-weight models |
| `--openai` `--anthropic` `--gemini` `--azure` | Proprietary APIs |
| `--custom MODEL --base-url URL` | Any other OpenAI-compatible endpoint |

Run `memento --providers` to see default models and which API keys are set. Run `memento --ollama --models` to list installed models. If you run `memento` with no provider flag, it uses `MEMENTO_PROVIDER` / `MEMENTO_MODEL` from `~/.config/memento/.env`, or Ollama if those aren't set.

Other options:

| Option | |
|---|---|
| `-f FILE` | attach a file (PDF, DOCX, XLSX, PPTX, image, audio, video…) |
| `-t search,fetch,code` | choose tools (`all`, `none`; default `search,fetch,code,math,documents`) |
| `--planner openai:gpt-4.1` | strong cloud planner + cheap/local executor |
| `--ctx 32768` | context budget (sets Ollama `num_ctx`) |
| `--short` | GAIA-style minimal answers |
| `--think` | allow Ollama reasoning models to think |
| `-v` | show tool outputs and task results |
| `--good` / `--bad` | rate the last answer (feeds the case memory) |

In interactive mode, type `/good` or `/bad` to rate an answer, `/file PATH` to attach a file, and `/exit` to quit.

### Picking a local model

Executor tasks need a model with good **tool calling**. With 8 GB of VRAM, `qwen3:8b` is a solid default. Other options: `qwen3:4b` (faster), `llama3.1:8b`, `mistral-nemo`. With 16 GB or more: `qwen3:14b`, `gpt-oss:20b`, `mistral-small3.2`. For the image and video tools, set `MEMENTO_VISION_MODEL=qwen2.5vl:7b`.

For llama.cpp, start `llama-server` with `--jinja` so tool calls work. For vLLM, add `--enable-auto-tool-choice --tool-call-parser hermes` (or the parser for your model).

### How it works

1. **Memory → Planner.** Memento retrieves similar past cases with BM25. Sources are your own rated runs in `~/.local/share/memento/cases.jsonl` plus the seed bank in `memory/memory.jsonl`. The planner sees successful plans to imitate and failed ones to avoid, then emits a JSON plan.
2. **Executor.** Each task runs with MCP tools: web search (DuckDuckGo out of the box; SearxNG/SerpAPI if configured), page/PDF fetch, a sandboxed code workspace, math, and document extraction.
3. **Loop.** The planner reads the results. It either answers or re-plans, for up to 3 cycles.
4. **Learn.** Each multi-step run is stored as a case. Rating it with `--good` or `--bad` turns it into a positive or negative example for future planning. No weights are updated.

Tool server logs go to `~/.cache/memento/logs/tools.log`. Per-session code workspaces live in `~/.cache/memento/sessions/`.

### Optional: SearxNG

DuckDuckGo works without setup. For heavier use, run SearxNG (`searxng-docker/`, needs `sudo pacman -S docker docker-compose`) and set `SEARXNG_URL` in `~/.config/memento/.env`.

### Research scripts (benchmarks / parametric memory)

The original paper scripts are still in `client/` (`no_parametric_cbr.py`, `parametric_memory_cbr.py`, `agent_local_server.py`). They need `./install.sh --memory` and talk to `OPENAI_API_KEY` / `OPENAI_BASE_URL` directly. To run them on a local model, set `OPENAI_BASE_URL=http://localhost:11434/v1`.

**Train the parametric memory retriever:**

```bash
cd memory
uv run python train_memory_retriever.py --train training_data.jsonl --output_dir ./ckpts/retriever \
  --use_plan --val_ratio 0.1 --batch_size 32 --lr 2e-5 --epochs 10 --save_best
```

Then set `MEMORY_JSONL_PATH`, `RETRIEVER_MODEL_PATH=../memory/ckpts/retriever/best.pt` etc. in `.env` and run `cd client && uv run python parametric_memory_cbr.py`.

---

## 🔧 Configuration

### Model Selection

- One model plays both roles by default. Use `--planner PROVIDER:MODEL` to split them, as in the paper (GPT-4.1 planner, o3 executor).
- Any OpenAI-compatible API or local server works. See `memento --providers`.

### Tool Configuration

- **Search**: DuckDuckGo by default; set `SEARXNG_URL` or `SERPAPI_API_KEY` to use those instead
- **Code Execution**: Customize import whitelist and security settings
- **Document Processing**: Set cache directories and processing limits

---

## 📊 Performance

### Benchmark Results

- **GAIA**: 87.88% (Val, Pass@3 Top-1) and **79.40%** (Test)
- **DeepResearcher**: **66.6% F1 / 80.4% PM**, with **+4.7–9.6** absolute gains on OOD datasets
- **SimpleQA**: **95.0%**
- **HLE**: **24.4% PM** (close to GPT-5 at 25.32%)

### Key Insights

- **Small, high-quality memory works best**: Retrieval **K=4** yields peak F1/PM
- **Planning + CBR consistently improves performance**
- **Concise, structured planning outperforms verbose deliberation**

---

## 🛠️ Development

### Project Structure

```
Memento/
├── memento/                     # `memento` CLI: providers, planner/executor loop, case memory
├── install.sh                   # Arch Linux installer
├── client/                      # Original research scripts
│   ├── agent.py                # Hierarchical client with planner–executor
│   ├── no_parametric_cbr.py    # Non-parametric case-based reasoning
│   ├── parametric_memory.py    # Parametric memory with neural retriever
│   ├── run_parametric.sh       # Convenience script for parametric mode
│   └── PARAMETRIC_MEMORY_GUIDE.md  # Detailed parametric memory guide
├── server/                      # MCP tool servers
│   ├── code_agent.py           # Code execution & workspace management
│   ├── search_tool.py          # Web search via SearxNG
│   ├── serp_search.py          # SERP-based search tool
│   ├── documents_tool.py       # Multi-format document processing
│   ├── image_tool.py           # Image analysis & captioning
│   ├── video_tool.py           # Video processing & narration
│   ├── excel_tool.py           # Spreadsheet processing
│   ├── math_tool.py            # Mathematical computations
│   ├── craw_page.py            # Web page crawling
│   └── ai_crawler.py           # Query-aware compression crawler
├── interpreters/                # Code execution backends
│   ├── docker_interpreter.py
│   ├── e2b_interpreter.py
│   ├── internal_python_interpreter.py
│   └── subprocess_interpreter.py
├── memory/                      # Memory components / data
│   ├── parametric_memory.py        # Case retriever for inference
│   ├── train_memory_retriever.py  # Retriever training script
│   ├── np_memory.py            # Non-parametric memory utilities
│   ├── retrain.sh              # Convenience script for retraining
│   ├── memory.jsonl            # Memory pool (cases with labels)
│   ├── training_data.jsonl     # Training data for retriever
│   └── ckpts/                  # Model checkpoints
│       └── retriever/
│           ├── best.pt         # Best performing model
│           └── last.pt         # Last epoch model
├── data/                        # Sample data / cases
├── searxng-docker/              # SearxNG Docker setup
├── Figure/                      # Figures for README/paper
├── README.md
├── requirements.txt
├── pyproject.toml
└── LICENSE
```

### Adding New Tools

1. Create a new FastMCP server in the `server/` directory
2. Implement your tool functions with proper error handling
3. Register the tool with the MCP protocol
4. Update the client's server list in `agent.py`

### Custom Interpreters

Extend the `interpreters/` module to add new execution backends:

```python
from interpreters.base import BaseInterpreter

class CustomInterpreter(BaseInterpreter):
    async def execute(self, code: str) -> str:
        # Your custom execution logic
        pass
```

---

## 📋 TODO

### Completed Features ✅

- [x] **Add Case Bank Reasoning**: Implemented parametric memory-based case retrieval with neural retriever
- [x] **Continual Learning Pipeline**: Automated training data collection and model retraining

### Upcoming Features & Improvements

- [ ] **Add User Personal Memory Mechanism**: Implement user-preference search
- [ ] **Refine Tools & Add More Tools**: Enhance existing tools and expand the tool ecosystem
- [ ] **Test More New Benchmarks**: Evaluate performance on additional benchmark datasets
- [ ] **Memory Compression**: Implement efficient memory pruning and compression strategies
- [ ] **Multi-modal Memory**: Extend memory to support images, videos, and other modalities

---

### Limitations

- **Long-horizon tasks**: GAIA Level-3 remains challenging due to compounding errors
- **Frontier knowledge**: HLE performance limited by tooling alone
- **Open-source coverage**: Limited executor validation in fully open pipelines

---

## 🙏 Acknowledgement

* Some of the code in the toolkits and interpreters is adapted from [Camel-AI](https://github.com/camel-ai/camel).

---

## 📚 Citation

If Memento helps your work, please cite:

```bibtex
@article{zhou2025mementofinetuningllmagents,
      title={Memento: Fine-tuning LLM Agents without Fine-tuning LLMs},
      author={Huichi Zhou and Yihang Chen and Siyuan Guo and Xue Yan and Kin Hei Lee and Zihan Wang and Ka Yiu Lee and Guchun Zhang and Kun Shao and Linyi Yang and Jun Wang},
      journal={arXiv preprint arXiv: 2508.16153},
      url={https://arxiv.org/abs/2508.16153},
      year={2025}
}

@article{huang2025deep,
  title={Deep Research Agents: A Systematic Examination And Roadmap},
  author={Huang, Yuxuan and Chen, Yihang and Zhang, Haozheng and Li, Kang and Fang, Meng and Yang, Linyi and Li, Xiaoguang and Shang, Lifeng and Xu, Songcen and Hao, Jianye and others},
  journal={arXiv preprint arXiv:2506.18096},
  year={2025}
}
```

For a broader overview, please check out our survey: [Github](https://github.com/ai-agents-2030/awesome-deep-research-agent)

---

## 🤝 Contributing

We welcome contributions! Please see our contributing guidelines for:

- Bug reports and feature requests
- Code contributions and pull requests
- Documentation improvements
- Tool and interpreter extensions

---

## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=Agent-on-the-Fly/Memento&type=Date)](https://www.star-history.com/#Agent-on-the-Fly/Memento&Date)
