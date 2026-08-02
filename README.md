# rl-mpquic

Dual-agent **hierarchical reinforcement learning** for real-time video
conferencing (WebRTC-like) over **(abstracted) Multipath QUIC**, simulated in
NS-3 and trained through the `ns3-ai` shared-memory bridge with PyTorch SAC.

Two agents cooperate at two timescales:

| Agent | Cadence | Observes | Acts |
|-------|---------|----------|------|
| **App** | every 1 s | aggregate RTT / jitter / loss / throughput / bitrate | target encoder bitrate (kbps) |
| **Path** | every frame (~33 ms) | per-path cwnd / sRTT / send-backlog / goodput / loss **+ the App agent's target bitrate** | per-path traffic split (softmax) |

The reward is a real-time video **QoE**: `a·VMAF(bitrate) − b·latency − c·jitter − d·loss`,
with weights grounded in ITU-T G.1070 / G.114 / Y.1541 and role profiles keyed on
G.1010 use-cases (`interactive` / `presenter` / `passive`).

## Architecture

```
configs/*.yaml            one config drives both backends
        │
train.py / evaluate.py    thin CLIs
        │
src/train/                config loader + dual-cadence loop + evaluation/baselines
        │
src/ns3env/               obs builders + QoE reward window
        │   ├── qoe.py            VMAF curve + QoE / path rewards
        │   ├── video_source.py   frame-size model (mirrors the C++ generator)
        │   └── dataplane.py      DataPlane ABC | MockRealtimeDataPlane | Ns3DataPlane
        │
src/rl/                   SAC (flat + permutation-equivariant) + App/Path wrappers
        │
ns3/                      C++ NS-3 scenario (vendored; symlinked into ns-3-dev)
```

**Multipath QUIC is abstracted** as N independent single-path TCP (or UDP) subflows,
each with its own bottleneck, AQM queue and bursty cross-traffic; the application
layer splits each frame's bytes across the subflows per the agent's ratio. NS-3 has no
native QUIC, and this keeps the focus on the scheduling/rate-control RL.

The **mock backend** mirrors the NS-3 bridge interface exactly (trace-driven per-path
capacity + a standing-queue model), so the env, reward, agents and training loop run
and are tested without compiling NS-3.

## Setup

Requires Python **3.12** (to match the `ns3-ai` pybind `.so` ABI). With
[`uv`](https://github.com/astral-sh/uv):

```bash
uv sync --extra dev
uv run pytest                      # unit + smoke tests, mock-only, no NS-3 needed
```

## Three commands

```bash
# 1. train on the headline non-stationary scenario (mock backend, ~4 h)
uv run python train.py --config configs/dynamic.yaml --backend mock --episodes 100

# 2. evaluate against baselines + the single-agent ablations
uv run python evaluate.py --config configs/dynamic.yaml --backend mock \
    --app runs/<run>/app.pth --path runs/<run>/path.pth --ablation

# 3. decide whether a change actually helped -- pass ONE CHECKPOINT PER TRAINING SEED
uv run python scripts/ab_eval.py --config configs/dynamic.yaml \
    --app  runs/<run>-s{1,2,3}/app.pth --path runs/<run>-s{1,2,3}/path.pth \
    --seeds 1000 2000 3000
```

For the NS-3 backend, build the C++ scenario into your NS-3 tree (`$NS3_DIR`, default
`~/ns-3-dev`) first, then add `--backend ns3`:

```bash
scripts/install_ns3_example.sh
cd ~/ns-3-dev && ./ns3 run "ns3ai_realtime_mpquic --selftest"   # C++ alone; must exit 0
```
