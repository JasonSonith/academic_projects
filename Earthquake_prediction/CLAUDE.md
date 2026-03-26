<<<<<<< HEAD
# Claude Code Configuration - Claude Flow V3

## Behavioral Rules (Always Enforced)

- Do what has been asked; nothing more, nothing less
- NEVER create files unless they're absolutely necessary for achieving your goal
- ALWAYS prefer editing an existing file to creating a new one
- NEVER proactively create documentation files (*.md) or README files unless explicitly requested
- NEVER save working files, text/mds, or tests to the root folder
- Never continuously check status after spawning a swarm — wait for results
- ALWAYS read a file before editing it
- NEVER commit secrets, credentials, or .env files

## File Organization

- NEVER save to root folder — use the directories below
- Use `/src` for source code files
- Use `/tests` for test files
- Use `/docs` for documentation and markdown files
- Use `/config` for configuration files
- Use `/scripts` for utility scripts
- Use `/examples` for example code

## Project Architecture

- Follow Domain-Driven Design with bounded contexts
- Keep files under 500 lines
- Use typed interfaces for all public APIs
- Prefer TDD London School (mock-first) for new code
- Use event sourcing for state changes
- Ensure input validation at system boundaries

### Project Config

- **Topology**: hierarchical-mesh
- **Max Agents**: 15
- **Memory**: hybrid
- **HNSW**: Enabled
- **Neural**: Enabled

## Build & Test

```bash
# Build
npm run build

# Test
npm test

# Lint
npm run lint
```

- ALWAYS run tests after making code changes
- ALWAYS verify build succeeds before committing

## Security Rules

- NEVER hardcode API keys, secrets, or credentials in source files
- NEVER commit .env files or any file containing secrets
- Always validate user input at system boundaries
- Always sanitize file paths to prevent directory traversal
- Run `npx @claude-flow/cli@latest security scan` after security-related changes

## Concurrency: 1 MESSAGE = ALL RELATED OPERATIONS

- All operations MUST be concurrent/parallel in a single message
- Use Claude Code's Task tool for spawning agents, not just MCP
- ALWAYS batch ALL todos in ONE TodoWrite call (5-10+ minimum)
- ALWAYS spawn ALL agents in ONE message with full instructions via Task tool
- ALWAYS batch ALL file reads/writes/edits in ONE message
- ALWAYS batch ALL Bash commands in ONE message

## Swarm Orchestration

- MUST initialize the swarm using CLI tools when starting complex tasks
- MUST spawn concurrent agents using Claude Code's Task tool
- Never use CLI tools alone for execution — Task tool agents do the actual work
- MUST call CLI tools AND Task tool in ONE message for complex work

### 3-Tier Model Routing (ADR-026)

| Tier | Handler | Latency | Cost | Use Cases |
|------|---------|---------|------|-----------|
| **1** | Agent Booster (WASM) | <1ms | $0 | Simple transforms (var→const, add types) — Skip LLM |
| **2** | Haiku | ~500ms | $0.0002 | Simple tasks, low complexity (<30%) |
| **3** | Sonnet/Opus | 2-5s | $0.003-0.015 | Complex reasoning, architecture, security (>30%) |

- Always check for `[AGENT_BOOSTER_AVAILABLE]` or `[TASK_MODEL_RECOMMENDATION]` before spawning agents
- Use Edit tool directly when `[AGENT_BOOSTER_AVAILABLE]`

## Swarm Configuration & Anti-Drift

- ALWAYS use hierarchical topology for coding swarms
- Keep maxAgents at 6-8 for tight coordination
- Use specialized strategy for clear role boundaries
- Use `raft` consensus for hive-mind (leader maintains authoritative state)
- Run frequent checkpoints via `post-task` hooks
- Keep shared memory namespace for all agents

```bash
npx @claude-flow/cli@latest swarm init --topology hierarchical --max-agents 8 --strategy specialized
```

## Swarm Execution Rules

- ALWAYS use `run_in_background: true` for all agent Task calls
- ALWAYS put ALL agent Task calls in ONE message for parallel execution
- After spawning, STOP — do NOT add more tool calls or check status
- Never poll TaskOutput or check swarm status — trust agents to return
- When agent results arrive, review ALL results before proceeding

## V3 CLI Commands

### Core Commands

| Command | Subcommands | Description |
|---------|-------------|-------------|
| `init` | 4 | Project initialization |
| `agent` | 8 | Agent lifecycle management |
| `swarm` | 6 | Multi-agent swarm coordination |
| `memory` | 11 | AgentDB memory with HNSW search |
| `task` | 6 | Task creation and lifecycle |
| `session` | 7 | Session state management |
| `hooks` | 17 | Self-learning hooks + 12 workers |
| `hive-mind` | 6 | Byzantine fault-tolerant consensus |

### Quick CLI Examples

```bash
npx @claude-flow/cli@latest init --wizard
npx @claude-flow/cli@latest agent spawn -t coder --name my-coder
npx @claude-flow/cli@latest swarm init --v3-mode
npx @claude-flow/cli@latest memory search --query "authentication patterns"
npx @claude-flow/cli@latest doctor --fix
```

## Available Agents (60+ Types)

### Core Development
`coder`, `reviewer`, `tester`, `planner`, `researcher`

### Specialized
`security-architect`, `security-auditor`, `memory-specialist`, `performance-engineer`

### Swarm Coordination
`hierarchical-coordinator`, `mesh-coordinator`, `adaptive-coordinator`

### GitHub & Repository
`pr-manager`, `code-review-swarm`, `issue-tracker`, `release-manager`

### SPARC Methodology
`sparc-coord`, `sparc-coder`, `specification`, `pseudocode`, `architecture`

## Memory Commands Reference

```bash
# Store (REQUIRED: --key, --value; OPTIONAL: --namespace, --ttl, --tags)
npx @claude-flow/cli@latest memory store --key "pattern-auth" --value "JWT with refresh" --namespace patterns

# Search (REQUIRED: --query; OPTIONAL: --namespace, --limit, --threshold)
npx @claude-flow/cli@latest memory search --query "authentication patterns"

# List (OPTIONAL: --namespace, --limit)
npx @claude-flow/cli@latest memory list --namespace patterns --limit 10

# Retrieve (REQUIRED: --key; OPTIONAL: --namespace)
npx @claude-flow/cli@latest memory retrieve --key "pattern-auth" --namespace patterns
```

## Quick Setup

```bash
claude mcp add claude-flow -- npx -y @claude-flow/cli@latest
npx @claude-flow/cli@latest daemon start
npx @claude-flow/cli@latest doctor --fix
```

## Claude Code vs CLI Tools

- Claude Code's Task tool handles ALL execution: agents, file ops, code generation, git
- CLI tools handle coordination via Bash: swarm init, memory, hooks, routing
- NEVER use CLI tools as a substitute for Task tool agents

## Support

- Documentation: https://github.com/ruvnet/claude-flow
- Issues: https://github.com/ruvnet/claude-flow/issues
=======
# Earthquake Prediction — Seismic Data Pipeline

## Project Overview
Python 3.12.3 seismic data analysis pipeline for earthquake prediction using the NLPSA (Nonlinear Phase Space Algorithm). Downloads broadband seismic waveforms from IRIS FDSN, labels phases (noise/P-wave/S-wave/coda), and preprocesses data for ML models.

**Key libraries:** ObsPy, PyTorch (CUDA 12), Pandas, NumPy, SciPy, Matplotlib

## Environment Setup
```bash
# Activate virtual environment (from project root)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Python 3.12.3, CUDA 12.x (via PyTorch 2.10)
```

## Directory Structure
```
src/                  # Main source code (all Python scripts go here)
scripts/              # Utility scripts (fill_datainfo.py)
csv/                  # Generated data — GITIGNORED, never commit
  raw_files/          #   Raw fetched CSVs
  fdsn_files/         #   FDSN event directories
  channels/           #   Channel-split and processed CSVs
mseed_data/           # Raw miniSEED files from IRIS
raw_data/             # External reference data
txt/                  # Text output files
literature/           # Research papers and references
directory_config/     # File management utilities
```

## Key Scripts

### 1. Fetch seismic data (`src/seismic_event_fetcher.py`)
Downloads waveforms from IRIS FDSN with phase labels via TauP ray tracing.
```bash
python src/seismic_event_fetcher.py \
    --station TATO --network IU \
    --start-date 2019-01-01 --end-date 2019-12-31 \
    --min-magnitude 4.0 --max-magnitude 7.0 \
    --max-distance 500 --pre-event-minutes 60
```
Output: `csv/raw_files/unprocessed/` (one CSV per event per channel)

### 2. Preprocess data (`src/preprocess.py`)
Three-stage pipeline (class `Preprocess`, no CLI args — imported and called):
- **Stage 1** `parse_channels()` — Split raw CSVs by channel (HHE/HHN/HHZ or HH1/HH2/HHZ)
- **Stage 2** `merge_channels()` — Merge channels into single rows, compute `power_val`
- **Stage 3** — Normalize and prepare for NLPSA

### 3. Cleanup invalid events (`src/cleanup_event_dirs.py`)
```bash
python src/cleanup_event_dirs.py            # dry-run
python src/cleanup_event_dirs.py --delete   # actually delete
```
Removes event dirs that are metadata-only or have < 360,000 noise rows per channel.

### 4. Fill data info (`scripts/fill_datainfo.py`)
Generates `csv/datainfo.xlsx` with statistics (power_val range, record counts, channel completeness).

## Data Pipeline Flow
```
IRIS FDSN → raw CSVs (per event, per channel)
  → parse_channels (split by channel)
  → merge_channels (combine HH1+HH2+HHZ into rows, add power_val)
  → normalize → NLPSA phase space analysis
```

## Gotchas & Important Notes
- **Data sizes:** Each channel CSV can be 50-80 MB; full datasets are multi-GB. Never commit `csv/`.
- **IRIS rate limits:** FDSN requests may be throttled. Use reasonable date ranges and `--max-events` to limit.
- **360K noise rows:** Cleanup script requires 360,000 noise rows per channel (60 min x 60 sec x 100 sps). Events below this threshold are invalid.
- **Channel naming:** Some stations use HHE/HHN/HHZ, others use HH1/HH2/HHZ. The `CHANNELS` list in `Preprocess` handles both: `['HHN', 'HHZ', 'HHE', 'HH1', 'HH2']`.
- **WSL2:** Project runs on WSL2. Watch for file locking issues on Windows-mounted paths (`/mnt/c/`).
- **No test suite:** There is currently no automated test suite.

## File Organization Rules
- Source code goes in `src/`
- Utility scripts go in `scripts/`
- Never commit `csv/`, `venv/`, `__pycache__/`, or `.pyc` files (covered by `.gitignore`)
- Keep generated data out of git — only code and configuration are tracked
>>>>>>> c61e9ce4e45583457d351de952e602100fbc3799
